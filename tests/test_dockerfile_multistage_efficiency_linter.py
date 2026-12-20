import dataclasses
import json
import unittest

from repo_ready.dockerfile_multistage_efficiency_linter import (
    DEFAULT_EXCLUDES,
    DEFAULT_THRESHOLDS,
    HEAVY_CONTEXT_PATHS,
    INFO,
    MANIFEST_FILES,
    MAX_STAGES,
    MAX_STAGE_COPY_SOURCES,
    RULE_SEVERITIES,
    RULES,
    SEVERITIES,
    STAGE_PREFIX,
    WARNING,
    MultistageFinding,
    lintDockerfileMultistage,
)

GOOD = """\
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
WORKDIR /src
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \\
    pip install --prefix=/install -r requirements.txt
COPY src/ ./src/
RUN python -m build

FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --from=builder /src/dist/app.whl /app/app.whl
ENTRYPOINT ["python", "-m", "app"]
"""

FULL_IGNORE = "\n".join(DEFAULT_EXCLUDES + ("__pycache__",)) + "\n"


def triples(findings: list[MultistageFinding]) -> list[tuple[int, str, str]]:
    """Reduce findings to ``(line, rule, severity)`` triples in reported order."""
    return [(f.line, f.rule, f.severity) for f in findings]


def rules(findings: list[MultistageFinding]) -> list[str]:
    return [f.rule for f in findings]


def only(findings: list[MultistageFinding], rule: str) -> list[MultistageFinding]:
    return [f for f in findings if f.rule == rule]


class TestConstants(unittest.TestCase):
    def test_rules_are_unique_and_complete(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertEqual(
            set(RULES),
            {
                "redundant_stage",
                "duplicate_stage",
                "missing_cache_mount",
                "install_before_manifest_copy",
                "missing_builder_cache_reuse",
                "unnecessary_copy_all",
                "oversized_build_context",
            },
        )

    def test_every_rule_has_severity_and_threshold(self) -> None:
        self.assertEqual(set(RULE_SEVERITIES), set(RULES))
        self.assertEqual(set(DEFAULT_THRESHOLDS), set(RULES))
        for rule in RULES:
            self.assertIn(RULE_SEVERITIES[rule], SEVERITIES)
            self.assertGreater(DEFAULT_THRESHOLDS[rule], 0)

    def test_severities(self) -> None:
        self.assertEqual(SEVERITIES, (WARNING, INFO))
        self.assertEqual(WARNING, "warning")
        self.assertEqual(INFO, "info")

    def test_info_rules(self) -> None:
        self.assertEqual(RULE_SEVERITIES["redundant_stage"], INFO)
        self.assertEqual(RULE_SEVERITIES["install_before_manifest_copy"], INFO)
        self.assertEqual(RULE_SEVERITIES["duplicate_stage"], WARNING)

    def test_heavy_context_paths(self) -> None:
        self.assertIn(".git", HEAVY_CONTEXT_PATHS)
        self.assertIn("node_modules", HEAVY_CONTEXT_PATHS)
        self.assertIn(".venv", HEAVY_CONTEXT_PATHS)
        self.assertEqual(len(HEAVY_CONTEXT_PATHS), len(set(HEAVY_CONTEXT_PATHS)))

    def test_default_excludes_cover_heavy_paths(self) -> None:
        result = lintDockerfileMultistage("FROM alpine:3.19\nCOPY . /app\n", dockerignore=FULL_IGNORE)
        self.assertEqual(only(result["findings"], "oversized_build_context"), [])

    def test_manifest_files_include_common_manifests(self) -> None:
        for name in ("requirements.txt", "pyproject.toml", "package.json", "go.mod", "Cargo.toml", "Gemfile"):
            self.assertIn(name, MANIFEST_FILES)

    def test_limits(self) -> None:
        self.assertGreater(MAX_STAGES, 1)
        self.assertGreater(MAX_STAGE_COPY_SOURCES, 1)
        self.assertEqual(STAGE_PREFIX, "stage-")


class TestFinding(unittest.TestCase):
    def test_is_frozen(self) -> None:
        finding = MultistageFinding(1, "redundant_stage", INFO, "unused", "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.line = 2  # type: ignore[misc]

    def test_equality_is_by_value(self) -> None:
        first = MultistageFinding(3, "duplicate_stage", WARNING, "b", "m")
        second = MultistageFinding(3, "duplicate_stage", WARNING, "b", "m")
        self.assertEqual(first, second)
        self.assertNotEqual(first, MultistageFinding(4, "duplicate_stage", WARNING, "b", "m"))

    def test_to_dict_is_json_serializable(self) -> None:
        finding = MultistageFinding(5, "duplicate_stage", WARNING, "stage-2", "message")
        payload = finding.to_dict()
        self.assertEqual(
            payload,
            {"line": 5, "rule": "duplicate_stage", "severity": "warning", "stage": "stage-2", "message": "message"},
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)


class TestCleanDockerfiles(unittest.TestCase):
    def test_good_dockerfile_has_no_findings(self) -> None:
        result = lintDockerfileMultistage(GOOD)
        self.assertEqual(result["findings"], [])
        self.assertTrue(result["ok"])
        self.assertEqual(result["score"], 100)
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["final_stage"], "stage-2")
        self.assertEqual([stage["name"] for stage in result["stages"]], ["builder", "stage-2"])
        self.assertEqual(result["summary"]["totals"], {rule: 0 for rule in RULES})

    def test_minimal_single_stage_is_clean(self) -> None:
        self.assertEqual(lintDockerfileMultistage("FROM alpine:3.19\nCMD [\"true\"]\n")["findings"], [])

    def test_empty_text_is_clean(self) -> None:
        result = lintDockerfileMultistage("")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["stages"], [])
        self.assertIsNone(result["final_stage"])
        self.assertTrue(result["ok"])

    def test_comment_only_text_is_clean(self) -> None:
        self.assertEqual(lintDockerfileMultistage("# syntax=docker/dockerfile:1\n\n# nothing\n")["findings"], [])

    def test_whitespace_only_text_is_clean(self) -> None:
        self.assertEqual(lintDockerfileMultistage("   \n\t\n  \n")["findings"], [])

    def test_text_without_from_is_clean(self) -> None:
        text = "ARG BASE=python:3.12\nRUN pip install flask\nCOPY . /app\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["stages"], [])

    def test_result_is_deterministic(self) -> None:
        text = (
            "FROM python:3.12 AS a\nCOPY . /a\n\n"
            "FROM python:3.12 AS b\nRUN pip install flask\n\n"
            "FROM python:3.12\nCOPY --from=b /x /x\n"
        )
        first = lintDockerfileMultistage(text)
        second = lintDockerfileMultistage(text)
        self.assertEqual(first, second)
        self.assertEqual(first["findings"], second["findings"])
        self.assertEqual(first["summary"], second["summary"])

    def test_findings_are_sorted_by_line_then_rule(self) -> None:
        text = (
            "FROM python:3.12\n"
            "RUN pip install flask\n"
            "COPY . /app\n"
            "RUN npm install\n"
        )
        result = lintDockerfileMultistage(text)
        keys = [(f.line, RULES.index(f.rule), f.message) for f in result["findings"]]
        self.assertEqual(keys, sorted(keys))

    def test_scoring_and_summary(self) -> None:
        text = "FROM python:3.12 AS a\nCOPY . /a\n\nFROM python:3.12\nRUN echo ok\n"
        result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
        findings = result["findings"]
        self.assertEqual(rules(findings), ["redundant_stage", "unnecessary_copy_all"])
        expected = 100 - DEFAULT_THRESHOLDS["redundant_stage"] - DEFAULT_THRESHOLDS["unnecessary_copy_all"]
        self.assertEqual(result["score"], expected)
        self.assertEqual(result["total"], len(findings))
        self.assertEqual(result["totals"]["redundant_stage"], 1)
        self.assertEqual(result["totals"]["duplicate_stage"], 0)
        self.assertEqual(result["severity_totals"], {WARNING: 1, INFO: 1})
        summary = result["summary"]
        self.assertEqual(summary["total"], result["total"])
        self.assertEqual(summary["totals"], result["totals"])
        self.assertEqual(summary["severity_totals"], result["severity_totals"])
        self.assertEqual(summary["score"], result["score"])
        self.assertEqual(summary["ok"], result["ok"])
        self.assertEqual(summary["stages"], result["stages"])
        self.assertEqual(summary["final_stage"], result["final_stage"])
        self.assertEqual(summary["context_sources"], result["context_sources"])
        self.assertEqual(summary["has_dockerignore"], result["has_dockerignore"])
        self.assertEqual(set(summary), set(result) - {"findings", "summary"})

    def test_score_never_goes_below_zero(self) -> None:
        text = "FROM python:3.12\nRUN pip install a && npm install b && apt-get install -y c\n"
        result = lintDockerfileMultistage(text, thresholds={rule: 100 for rule in RULES})
        self.assertEqual(result["score"], 0)

    def test_thresholds_override(self) -> None:
        text = "FROM python:3.12 AS a\nRUN echo a\n\nFROM python:3.12\nRUN echo b\n"
        result = lintDockerfileMultistage(text, thresholds={"redundant_stage": 0})
        self.assertEqual(result["score"], 100)
        self.assertEqual(result["findings"][0].rule, "redundant_stage")


class TestInputHandling(unittest.TestCase):
    def test_non_string_text_raises_type_error(self) -> None:
        for value in (None, b"FROM alpine\n", 42, ["FROM alpine"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    lintDockerfileMultistage(value)  # type: ignore[arg-type]

    def test_bad_dockerignore_type_raises_type_error(self) -> None:
        for value in (42, b".git", 3.5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    lintDockerfileMultistage("FROM alpine:3.19\n", dockerignore=value)

    def test_bad_thresholds_raise(self) -> None:
        with self.assertRaises(TypeError):
            lintDockerfileMultistage(GOOD, thresholds=["not", "a", "mapping"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lintDockerfileMultistage(GOOD, thresholds={"not_a_rule": 5})
        with self.assertRaises(ValueError):
            lintDockerfileMultistage(GOOD, thresholds={"redundant_stage": -1})
        with self.assertRaises(ValueError):
            lintDockerfileMultistage(GOOD, thresholds={"redundant_stage": True})  # type: ignore[dict-item]

    def test_bad_context_bytes_raise(self) -> None:
        with self.assertRaises(TypeError):
            lintDockerfileMultistage(GOOD, contextBytes="big")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lintDockerfileMultistage(GOOD, contextBytes=True)
        with self.assertRaises(ValueError):
            lintDockerfileMultistage(GOOD, contextBytes=-1)
        with self.assertRaises(ValueError):
            lintDockerfileMultistage(GOOD, maxContextBytes=0)
        with self.assertRaises(ValueError):
            lintDockerfileMultistage(GOOD, maxContextBytes=True)  # type: ignore[arg-type]

    def test_returns_multistage_finding_objects(self) -> None:
        result = lintDockerfileMultistage("FROM python:3.12\nRUN pip install flask\n")
        self.assertIsInstance(result["findings"], list)
        self.assertTrue(all(isinstance(f, MultistageFinding) for f in result["findings"]))
        payload = json.loads(json.dumps([f.to_dict() for f in result["findings"]]))
        self.assertEqual(payload[0]["rule"], "missing_cache_mount")

    def test_keywords_are_case_insensitive(self) -> None:
        text = (
            "from python:3.12 as build\n"
            "copy requirements.txt .\n"
            "run --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt\n"
            "from python:3.12\n"
            "copy --from=build /usr/local /usr/local\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_leading_and_trailing_whitespace_is_ignored(self) -> None:
        text = "  FROM python:3.12 AS a  \n\tRUN echo hi\t\n\n  FROM python:3.12  \n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(1, "redundant_stage", INFO)])

    def test_crlf_line_endings(self) -> None:
        text = "FROM python:3.12 AS a\r\nRUN echo hi\r\nFROM python:3.12\r\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(1, "redundant_stage", INFO)])

    def test_trailing_continuation_at_end_of_file(self) -> None:
        text = "FROM alpine:3.19\nRUN echo hi \\\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])


class TestLogicalLines(unittest.TestCase):
    def test_continuation_is_joined_and_reports_first_line(self) -> None:
        text = (
            "FROM python:3.12\n"
            "COPY requirements.txt .\n"
            "RUN --mount=type=cache,target=/root/.cache/pip \\\n"
            "    pip install \\\n"
            "    flask\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_continuation_keeps_words_separate(self) -> None:
        # ``pip install \\`` + ``flask`` keeps the blank before the backslash.
        text = "FROM python:3.12\nRUN pip install \\\n    flask\n"
        self.assertEqual(triples(lintDockerfileMultistage(text)["findings"])[:1], [(2, "missing_cache_mount", WARNING)])

    def test_continuation_inside_a_word_joins_it(self) -> None:
        text = "FROM python:3.12\nRUN p\\\nip install flask\n"
        self.assertEqual(triples(lintDockerfileMultistage(text)["findings"])[:1], [(2, "missing_cache_mount", WARNING)])

    def test_comments_and_blanks_inside_continuation_are_dropped(self) -> None:
        text = (
            "FROM python:3.12\n"
            "COPY requirements.txt .\n"
            "RUN echo a \\\n"
            "    # explain\n"
            "\n"
            "    && pip install flask\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule) for f in only(result["findings"], "missing_cache_mount")],
            [(3, "missing_cache_mount")],
        )

    def test_escape_directive_changes_the_escape_character(self) -> None:
        text = (
            "# escape=`\n"
            "FROM python:3.12\n"
            "RUN pip install `\n"
            "    flask\n"
        )
        self.assertEqual(triples(lintDockerfileMultistage(text)["findings"])[0], (3, "missing_cache_mount", WARNING))

    def test_comment_lines_do_not_break_stage_state(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "# install\n"
            "RUN echo ok\n"
            "FROM python:3.12 AS final\n"
            "COPY --from=build /x /x\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])


class TestStages(unittest.TestCase):
    def test_stage_names_and_indexes(self) -> None:
        text = "FROM python:3.12 AS Builder\nFROM python:3.12\nFROM scratch AS Scratch\n"
        result = lintDockerfileMultistage(text)
        stages = result["stages"]
        self.assertEqual(
            [(s["name"], s["index"], s["line"], s["image"]) for s in stages],
            [
                ("builder", 0, 1, "python:3.12"),
                ("stage-2", 1, 2, "python:3.12"),
                ("scratch", 2, 3, "scratch"),
            ],
        )
        self.assertEqual(result["final_stage"], "scratch")

    def test_last_from_is_final_stage(self) -> None:
        text = "FROM python:3.12 AS first\nRUN echo 1\nFROM python:3.12 AS second\nRUN echo 2\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["final_stage"], "second")
        self.assertEqual([s["used"] for s in result["stages"]], [False, True])

    def test_from_flags_are_ignored_for_image(self) -> None:
        text = "FROM --platform=linux/amd64 python:3.12 AS build\nCOPY --from=build /x /x\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["stages"][0]["image"], "python:3.12")
        self.assertEqual(result["findings"], [])

    def test_from_referencing_earlier_stage_inherits_instructions(self) -> None:
        text = (
            "FROM python:3.12 AS base\n"
            "ENV A=1\n"
            "FROM base AS app\n"
            "COPY app.py /app.py\n"
        )
        result = lintDockerfileMultistage(text)
        # ``FROM base`` names a declared stage: its instructions become the
        # beginning of the inheriting stage, and ``base`` itself is unused by
        # any ``COPY --from`` / ``RUN --mount``.
        self.assertEqual(result["stages"][1]["image"], "base")
        self.assertEqual([(f.line, f.rule, f.stage) for f in result["findings"]], [(1, "redundant_stage", "base")])

    def test_inherited_stage_instructions_are_analysed(self) -> None:
        text = (
            "FROM python:3.12 AS base\n"
            "RUN pip install flask\n"
            "\n"
            "FROM base AS app\n"
            "COPY app.py /app.py\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=app /app /app\n"
        )
        result = lintDockerfileMultistage(text)
        # Reported in message order within the line: the inherited ``app``
        # finding and the ``base`` finding.
        self.assertEqual(
            sorted((f.line, f.rule, f.stage) for f in result["findings"] if f.rule == "missing_cache_mount"),
            [(2, "missing_cache_mount", "app"), (2, "missing_cache_mount", "base")],
        )

    def test_duplicate_unnamed_stage_names(self) -> None:
        text = "FROM python:3.12 AS a\nRUN echo x\nFROM python:3.12 AS b\nRUN echo x\nFROM python:3.12\n"
        result = lintDockerfileMultistage(text)
        duplicate = only(result["findings"], "duplicate_stage")
        self.assertEqual(len(duplicate), 1)
        self.assertEqual(duplicate[0].stage, "b")
        self.assertEqual(duplicate[0].line, 3)
        self.assertIn("a", duplicate[0].message)


class TestRedundantAndDuplicateStages(unittest.TestCase):
    def test_unused_stage_is_redundant(self) -> None:
        text = (
            "FROM python:3.12 AS unused\n"
            "RUN echo nothing\n"
            "\n"
            "FROM python:3.12 AS final\n"
            "RUN echo done\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(1, "redundant_stage", INFO)])
        finding = result["findings"][0]
        self.assertEqual(finding.stage, "unused")
        self.assertIn("unused", finding.message)

    def test_stage_used_by_copy_from_is_not_redundant(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /app /app\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_stage_used_by_buildkit_run_mount_is_not_redundant(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12\n"
            "RUN --mount=type=bind,from=build,source=/app,target=/app echo ok\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_transitive_use_keeps_intermediate_stage(self) -> None:
        text = (
            "FROM python:3.12 AS base\n"
            "RUN echo base\n"
            "\n"
            "FROM base AS middle\n"
            "RUN echo middle\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=middle /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        # ``middle`` is used by the final stage; ``base`` is not referenced by a
        # ``COPY --from`` / ``RUN --mount`` anywhere (its content was inherited
        # into ``middle`` by ``FROM base``).
        self.assertEqual([(f.line, f.stage) for f in result["findings"]], [(1, "base")])

    def test_stage_only_used_by_unused_stage_is_redundant(self) -> None:
        text = (
            "FROM python:3.12 AS base\n"
            "RUN echo base\n"
            "\n"
            "FROM base AS middle\n"
            "RUN echo middle\n"
            "\n"
            "FROM python:3.12\n"
            "RUN echo final\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "base"), (4, "redundant_stage", "middle")],
        )

    def test_numeric_from_reference_counts_as_use(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=0 /x /x\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_forward_from_reference_is_not_a_stage_use(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /x /x\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_external_image_from_reference_is_not_a_stage(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=nginx:latest /etc/nginx /etc/nginx\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(1, "redundant_stage", INFO)])

    def test_duplicate_stage_is_reported_once_and_not_as_redundant(self) -> None:
        text = (
            "FROM python:3.12 AS first\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12 AS second\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=first /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(4, "duplicate_stage", WARNING)])
        self.assertIn("first", result["findings"][0].message)

    def test_duplicate_stage_is_not_also_reported_as_redundant(self) -> None:
        text = (
            "FROM python:3.12 AS second\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12 AS first\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=first /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "second"), (4, "duplicate_stage", "first")],
        )

    def test_three_identical_stages_report_two_duplicates(self) -> None:
        text = (
            "FROM python:3.12 AS a\nRUN echo same\n"
            "FROM python:3.12 AS b\nRUN echo same\n"
            "FROM python:3.12 AS c\nRUN echo same\n"
            "FROM python:3.12\nCOPY --from=c /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        duplicates = only(result["findings"], "duplicate_stage")
        self.assertEqual([(f.line, f.stage) for f in duplicates], [(3, "b"), (5, "c")])
        self.assertEqual([(f.line, f.stage) for f in only(result["findings"], "redundant_stage")], [(1, "a")])

    def test_duplicate_comparison_ignores_continuation_layout(self) -> None:
        text = (
            "FROM python:3.12 AS a\n"
            "COPY requirements.txt .\n"
            "RUN --mount=type=cache,target=/root/.cache/pip pip install flask\n"
            "FROM python:3.12 AS b\n"
            "COPY requirements.txt .\n"
            "RUN --mount=type=cache,target=/root/.cache/pip \\\n"
            "    pip install flask\n"
            "FROM python:3.12\n"
            "COPY --from=a /x /x\n"
            "COPY --from=b /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(4, "duplicate_stage", WARNING)])
        self.assertIn("stage a", result["findings"][0].message)

    def test_different_stages_are_not_duplicates(self) -> None:
        text = "FROM python:3.12 AS a\nRUN echo a\nFROM python:3.12 AS b\nRUN echo b\nFROM python:3.12\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "duplicate_stage"), [])

    def test_duplicate_stage_used_by_final_stage(self) -> None:
        text = (
            "FROM python:3.12 AS a\nRUN echo same\n"
            "FROM python:3.12 AS b\nRUN echo same\n"
            "FROM python:3.12\nCOPY --from=b /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "a"), (3, "duplicate_stage", "b")],
        )

    def test_final_stage_duplicating_unused_stage(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12\n"
            "RUN echo same\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "build"), (4, "duplicate_stage", "stage-2")],
        )

    def test_final_stage_duplicating_earlier_stage_body(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "COPY copy.txt /copy.txt\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12\n"
            "COPY copy.txt /copy.txt\n"
            "RUN echo same\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "build"), (5, "duplicate_stage", "stage-2")],
        )

    def test_duplicate_body_with_an_extra_copy_is_not_a_duplicate(self) -> None:
        # The final stage repeats the earlier body and adds ``COPY --from``:
        # the bodies differ, so it is not a duplicate.
        text = (
            "FROM python:3.12 AS build\n"
            "COPY copy.txt /copy.txt\n"
            "RUN echo same\n"
            "\n"
            "FROM python:3.12\n"
            "COPY copy.txt /copy.txt\n"
            "RUN echo same\n"
            "COPY --from=build /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["findings"], [])


class TestCacheMounts(unittest.TestCase):
    def test_pip_install_without_cache_mount(self) -> None:
        text = "FROM python:3.12\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            triples(result["findings"]),
            [(3, "missing_cache_mount", WARNING), (3, "missing_builder_cache_reuse", WARNING)],
        )
        self.assertEqual(only(result["findings"], "missing_cache_mount")[0].stage, "stage-1")

    def test_cache_mount_satisfies_rule(self) -> None:
        text = "FROM python:3.12\nCOPY requirements.txt .\nRUN --mount=type=cache,target=/root/.cache/pip pip install flask\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_cache_mount_with_other_flags(self) -> None:
        text = (
            "FROM python:3.12\n"
            "COPY requirements.txt .\n"
            "RUN --mount=type=cache,id=pip,target=/root/.cache/pip,sharing=locked \\\n"
            "    pip install --no-cache-dir flask\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_non_cache_mount_does_not_satisfy_rule(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "COPY requirements.txt .\n"
            "RUN --mount=type=secret,id=netrc pip install flask\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /usr/local/lib /usr/local/lib\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(3, "missing_cache_mount", WARNING)])

    def test_every_uncached_run_is_reported(self) -> None:
        text = "FROM python:3.12\nRUN pip install flask\nRUN apt-get update\nRUN npm install\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule) for f in result["findings"] if f.rule == "missing_cache_mount"],
            [(2, "missing_cache_mount"), (4, "missing_cache_mount")],
        )

    def test_install_combined_with_other_command_splits(self) -> None:
        text = "FROM python:3.12\nRUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "missing_cache_mount")[0].line, 2)

    def test_multiple_package_managers_in_one_run(self) -> None:
        text = "FROM node:20\nRUN apt-get install -y curl && npm ci\n"
        result = lintDockerfileMultistage(text)
        finding = only(result["findings"], "missing_cache_mount")[0]
        self.assertIn("apt-get", finding.message)
        self.assertIn("npm", finding.message)

    def test_package_manager_matrix(self) -> None:
        commands = [
            "pip install flask",
            "pip3 install flask",
            "python -m pip install flask",
            "python3.12 -m pip install flask",
            "uv pip install flask",
            "poetry install",
            "npm ci",
            "npm install",
            "yarn install",
            "pnpm install",
            "apt-get install -y curl",
            "apt install -y curl",
            "apk add --no-cache curl",
            "composer install",
            "bundle install",
            "cargo fetch",
            "go mod download",
            "gem install rails",
            "mvn package",
            "gradle build",
            "dotnet restore",
            "conda install numpy",
        ]
        for command in commands:
            with self.subTest(command=command):
                text = f"FROM alpine:3.19\nRUN {command}\n"
                self.assertEqual(
                    triples(lintDockerfileMultistage(text)["findings"])[:1],
                    [(2, "missing_cache_mount", WARNING)],
                )

    def test_non_install_commands_are_ignored(self) -> None:
        text = (
            "FROM python:3.12\n"
            "RUN echo pip install flask\n"
            "RUN pip --version\n"
            "RUN go build ./...\n"
            "RUN npm run build\n"
            "RUN apt-get update\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_quoted_install_in_echo_is_ignored(self) -> None:
        text = "FROM python:3.12\nRUN echo \"pip install flask\"\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_echo_of_install_command_is_ignored(self) -> None:
        text = "FROM python:3.12\nRUN echo pip install flask\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_install_wrapper_commands_are_detected(self) -> None:
        for command in (
            "if true; then pip install flask; fi",
            "env PIP_NO_CACHE_DIR=1 pip install flask",
            "sudo apt-get install -y curl",
            "cd app && npm ci",
        ):
            with self.subTest(command=command):
                text = f"FROM python:3.12\nRUN {command}\n"
                self.assertEqual(
                    only(lintDockerfileMultistage(text)["findings"], "missing_cache_mount")[0].line,
                    2,
                )

    def test_heredoc_body_is_not_an_install(self) -> None:
        text = "FROM python:3.12\nRUN <<EOF\necho pip install flask\nEOF\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_cache_mount_only_after_install_does_not_help_that_run(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "COPY requirements.txt .\n"
            "RUN pip install flask\n"
            "RUN --mount=type=cache,target=/root/.cache/pip pip install flask\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /usr/local/lib /usr/local/lib\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(triples(result["findings"]), [(3, "missing_cache_mount", WARNING)])


class TestManifestCopyOrder(unittest.TestCase):
    def test_manifest_copied_before_install_is_clean(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "COPY requirements.txt .\n"
            "RUN pip install -r requirements.txt\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /x /x\n"
        )
        self.assertEqual(triples(lintDockerfileMultistage(text)["findings"]), [(3, "missing_cache_mount", WARNING)])

    def test_install_before_manifest_copy(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN pip install flask\n"
            "COPY requirements.txt .\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            triples(result["findings"]),
            [(2, "missing_cache_mount", WARNING), (2, "install_before_manifest_copy", INFO)],
        )

    def test_install_without_any_manifest_copy(self) -> None:
        text = "FROM python:3.12\nRUN npm ci\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "install_before_manifest_copy")[0].line, 2)

    def test_no_manifest_rule_when_there_is_no_install(self) -> None:
        text = "FROM python:3.12\nCOPY requirements.txt .\nRUN echo hi\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_manifest_rule_reported_once_per_stage(self) -> None:
        text = (
            "FROM python:3.12\n"
            "RUN pip install a\n"
            "RUN npm install b\n"
            "COPY package.json .\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(len(only(result["findings"], "install_before_manifest_copy")), 1)

    def test_install_with_cache_mount_before_manifest_is_not_flagged(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "COPY requirements.txt .\n"
            "RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /usr/local/lib /usr/local/lib\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_cached_install_with_manifest_after_copy_is_flagged(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN --mount=type=cache,target=/root/.cache/pip pip install flask\n"
            "COPY requirements.txt .\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /usr/local/lib /usr/local/lib\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(2, "install_before_manifest_copy", "build")],
        )

    def test_manifest_copy_from_stage_does_not_count(self) -> None:
        text = (
            "FROM python:3.12 AS deps\n"
            "COPY requirements.txt .\n"
            "RUN pip install -r requirements.txt\n"
            "\n"
            "FROM python:3.12\n"
            "RUN pip install flask\n"
            "COPY --from=deps /requirements.txt .\n"
        )
        result = lintDockerfileMultistage(text)
        final_findings = [f for f in result["findings"] if f.stage == "stage-2"]
        self.assertIn("install_before_manifest_copy", rules(final_findings))

    def test_manifest_matrix(self) -> None:
        for manifest in ("pyproject.toml", "package.json", "go.mod", "Cargo.toml", "Gemfile", "pom.xml", "app.csproj"):
            with self.subTest(manifest=manifest):
                clean = f"FROM alpine:3.19\nCOPY {manifest} .\nRUN pip install x\n"
                self.assertNotIn("install_before_manifest_copy", rules(lintDockerfileMultistage(clean)["findings"]))
                bad = f"FROM alpine:3.19\nRUN pip install x\nCOPY {manifest} .\n"
                self.assertIn("install_before_manifest_copy", rules(lintDockerfileMultistage(bad)["findings"]))

    def test_manifest_in_subdirectory_is_recognised(self) -> None:
        text = "FROM node:20\nCOPY web/package.json web/\nRUN npm install\n"
        self.assertNotIn("install_before_manifest_copy", rules(lintDockerfileMultistage(text)["findings"]))

    def test_copy_json_form_manifest(self) -> None:
        text = 'FROM python:3.12\nCOPY ["requirements.txt", "."]\nRUN pip install -r requirements.txt\n'
        self.assertNotIn("install_before_manifest_copy", rules(lintDockerfileMultistage(text)["findings"]))

    def test_install_without_manifest_but_used_only_as_builder(self) -> None:
        text = (
            "FROM python:3.12 AS deps\n"
            "RUN pip install flask\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=deps /usr/local/lib /usr/local/lib\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "install_before_manifest_copy")[0].stage, "deps")
        self.assertEqual(only(result["findings"], "missing_builder_cache_reuse"), [])


class TestBuilderCacheReuse(unittest.TestCase):
    def test_final_stage_installing_dependencies_is_flagged(self) -> None:
        text = "FROM python:3.12\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            triples(result["findings"]),
            [(3, "missing_cache_mount", WARNING), (3, "missing_builder_cache_reuse", WARNING)],
        )

    def test_builder_pattern_is_clean(self) -> None:
        self.assertEqual(lintDockerfileMultistage(GOOD)["findings"], [])

    def test_final_stage_cached_install_is_clean(self) -> None:
        text = "FROM python:3.12\nCOPY requirements.txt .\nRUN --mount=type=cache,target=/root/.cache/pip pip install flask\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_missing_builder_cache_reuse_reported_once(self) -> None:
        text = "FROM python:3.12\nRUN pip install a\nRUN npm install b\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(len(only(result["findings"], "missing_builder_cache_reuse")), 1)
        self.assertEqual(only(result["findings"], "missing_builder_cache_reuse")[0].line, 2)

    def test_non_final_uncached_stage_with_final_copy_is_not_builder_flagged(self) -> None:
        text = (
            "FROM python:3.12 AS deps\n"
            "COPY requirements.txt .\n"
            "RUN pip install -r requirements.txt\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=deps /usr/local /usr/local\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "missing_builder_cache_reuse"), [])
        self.assertEqual([f.rule for f in result["findings"]], ["missing_cache_mount"])


class TestCopyAllAndBuildContext(unittest.TestCase):
    def test_copy_all_is_flagged_even_with_full_dockerignore(self) -> None:
        text = "FROM python:3.12\nCOPY . /app\n"
        result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
        self.assertEqual(triples(result["findings"]), [(2, "unnecessary_copy_all", WARNING)])

    def test_copy_all_variants(self) -> None:
        for source in (".", "./", "*"):
            with self.subTest(source=source):
                text = f"FROM alpine:3.19\nCOPY {source} /app\n"
                result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
                self.assertEqual([f.rule for f in result["findings"]], ["unnecessary_copy_all"])

    def test_add_all_is_flagged(self) -> None:
        text = "FROM alpine:3.19\nADD . /app\n"
        result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
        self.assertEqual(triples(result["findings"]), [(2, "unnecessary_copy_all", WARNING)])

    def test_copy_all_per_instruction(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /a\nCOPY . /b\n"
        result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
        self.assertEqual(triples(result["findings"]), [(2, "unnecessary_copy_all", WARNING), (3, "unnecessary_copy_all", WARNING)])

    def test_copy_from_stage_is_not_copy_all(self) -> None:
        text = "FROM alpine:3.19 AS build\nRUN echo x\nFROM alpine:3.19\nCOPY --from=build / /app\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_specific_copy_is_not_flagged(self) -> None:
        text = "FROM alpine:3.19\nCOPY app.py /app/app.py\n"
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_copy_all_in_duplicate_stage_is_only_a_duplicate(self) -> None:
        text = (
            "FROM alpine:3.19 AS a\nCOPY . /a\n"
            "FROM alpine:3.19 AS b\nCOPY . /a\n"
            "FROM alpine:3.19\nRUN echo x\n"
        )
        result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "a"), (2, "unnecessary_copy_all", "a"), (3, "duplicate_stage", "b")],
        )

    def test_context_sources_are_collected_and_deduplicated(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "COPY requirements.txt ./\n"
            "COPY src/ /src\n"
            "RUN pip install -r requirements.txt\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /src /src\n"
            "COPY requirements.txt /tmp/\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["context_sources"], ["requirements.txt", "src"])

    def test_variable_sources_are_not_counted_as_literals(self) -> None:
        text = "ARG SRC=src\nFROM alpine:3.19\nCOPY $SRC /src\nCOPY ${SRC:-lib} /lib\n"
        result = lintDockerfileMultistage(text)
        # Variable sources are build arguments, not fixed context paths.
        self.assertEqual(result["context_sources"], [])

    def test_json_copy_sources(self) -> None:
        text = 'FROM alpine:3.19\nCOPY ["a.txt", "b.txt", "/app/"]\n'
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["context_sources"], ["a.txt", "b.txt"])


class TestOversizedBuildContext(unittest.TestCase):
    def test_missing_dockerignore_with_copy_all(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        result = lintDockerfileMultistage(text, dockerignore="")
        findings = only(result["findings"], "oversized_build_context")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].line, 2)
        self.assertEqual(findings[0].stage, "stage-1")
        for path in HEAVY_CONTEXT_PATHS:
            self.assertIn(path, findings[0].message)

    def test_none_dockerignore_does_not_claim_missing_file(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "oversized_build_context"), [])
        self.assertFalse(result["has_dockerignore"])

    def test_partial_dockerignore_names_unexcluded_paths(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        result = lintDockerfileMultistage(text, dockerignore=".git\nnode_modules\n")
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertIn(".venv", finding.message)
        self.assertIn("target", finding.message)
        self.assertNotIn(".git", finding.message.split(": ", 1)[1])
        self.assertNotIn("node_modules", finding.message)

    def test_complete_dockerignore_avoids_oversized_rule(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        result = lintDockerfileMultistage(text, dockerignore=FULL_IGNORE)
        self.assertTrue(result["has_dockerignore"])
        self.assertEqual(only(result["findings"], "oversized_build_context"), [])

    def test_dockerignore_negation_puts_git_back(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        ignore = FULL_IGNORE + "!.git\n"
        result = lintDockerfileMultistage(text, dockerignore=ignore)
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertIn(".git", finding.message)

    def test_dockerignore_wildcard_and_leading_slash(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        ignore = "/.git\nnode_modules/**\n*venv\n**/__pycache__\ndist\nbuild\ntarget\n.tox\n.nox\n.mypy_cache\n.pytest_cache\ncoverage\n"
        result = lintDockerfileMultistage(text, dockerignore=ignore)
        self.assertEqual(only(result["findings"], "oversized_build_context"), [])

    def test_dockerignore_variants_are_all_considered(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        result = lintDockerfileMultistage(text, dockerignore={"root": FULL_IGNORE, "empty": ""})
        self.assertEqual(len(only(result["findings"], "oversized_build_context")), 1)

    def test_dockerignore_mapping_single_variant(self) -> None:
        text = "FROM alpine:3.19\nCOPY . /app\n"
        result = lintDockerfileMultistage(text, dockerignore={".dockerignore": FULL_IGNORE})
        self.assertEqual(only(result["findings"], "oversized_build_context"), [])

    def test_too_many_stages(self) -> None:
        blocks = []
        for index in range(MAX_STAGES + 1):
            blocks.append(f"FROM alpine:3.19 AS s{index}\nRUN echo {index}\n")
        blocks.append("FROM alpine:3.19 AS final\nRUN echo final\n")
        text = "".join(blocks)
        result = lintDockerfileMultistage(text)
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertIn("stages", finding.message)
        self.assertEqual(finding.line, (MAX_STAGES + 1) * 2 + 1)

    def test_exactly_max_stages_is_not_oversized(self) -> None:
        text = "".join(f"FROM alpine:3.19 AS s{index}\nRUN echo {index}\n" for index in range(MAX_STAGES))
        result = lintDockerfileMultistage(text)
        self.assertEqual(only(result["findings"], "oversized_build_context"), [])

    def test_too_many_context_sources(self) -> None:
        lines = ["FROM alpine:3.19"]
        for index in range(MAX_STAGE_COPY_SOURCES + 1):
            lines.append(f"COPY file{index}.txt /app/")
        result = lintDockerfileMultistage("\n".join(lines) + "\n")
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertIn("context sources", finding.message)
        self.assertEqual(finding.line, 1)

    def test_exactly_max_context_sources_is_not_oversized(self) -> None:
        lines = ["FROM alpine:3.19"]
        for index in range(MAX_STAGE_COPY_SOURCES):
            lines.append(f"COPY file{index}.txt /app/")
        self.assertEqual(only(lintDockerfileMultistage("\n".join(lines) + "\n")["findings"], "oversized_build_context"), [])

    def test_context_bytes_over_limit(self) -> None:
        result = lintDockerfileMultistage(GOOD, contextBytes=2048, maxContextBytes=1024)
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertIn("2048", finding.message)

    def test_context_bytes_at_limit_is_fine(self) -> None:
        result = lintDockerfileMultistage(GOOD, contextBytes=1024, maxContextBytes=1024)
        self.assertEqual(result["findings"], [])

    def test_context_bytes_default_limit(self) -> None:
        result = lintDockerfileMultistage(GOOD, contextBytes=1)
        self.assertEqual(result["findings"], [])

    def test_oversized_without_stages_points_at_line_one(self) -> None:
        result = lintDockerfileMultistage("# comment\n", contextBytes=5000, maxContextBytes=100)
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertEqual(finding.line, 1)
        self.assertIsNone(finding.stage)

    def test_oversized_without_copy_all_uses_final_from_line(self) -> None:
        lines = ["FROM alpine:3.19"]
        for index in range(MAX_STAGE_COPY_SOURCES + 1):
            lines.append(f"COPY file{index}.txt /app/")
        lines.append("FROM alpine:3.19")
        result = lintDockerfileMultistage("\n".join(lines) + "\n")
        finding = only(result["findings"], "oversized_build_context")[0]
        self.assertEqual(finding.line, len(lines))


class TestEdgeCases(unittest.TestCase):
    def test_arg_expansion_in_from_image(self) -> None:
        text = "ARG PY=python:3.12\nFROM ${PY}-slim AS base\nRUN echo ok\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["stages"][0]["image"], "python:3.12-slim")

    def test_arg_default_expansion_in_from_image(self) -> None:
        text = "FROM ${BASE:-python:3.12} AS base\nRUN echo ok\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["stages"][0]["image"], "python:3.12")

    def test_stage_arg_shadows_global_arg(self) -> None:
        # The stage's own ``ARG DEP=unused`` replaces the global default, so the
        # ``COPY --from=${DEP}`` reads ``from=unused``: it is an external image
        # and the ``deps`` stage is not used.
        text = (
            "ARG DEP=deps\n"
            "FROM python:3.12 AS deps\n"
            "RUN echo deps\n"
            "\n"
            "FROM python:3.12 AS build\n"
            "ARG DEP=unused\n"
            "COPY --from=${DEP} /x /x\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(2, "redundant_stage", "deps")],
        )

    def test_stage_arg_without_default_hides_global_arg(self) -> None:
        text = (
            "ARG DEP=deps\n"
            "FROM python:3.12 AS deps\n"
            "RUN echo deps\n"
            "\n"
            "FROM python:3.12 AS build\n"
            "ARG DEP\n"
            "COPY --from=${DEP} /x /x\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=build /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual([(f.line, f.stage) for f in only(result["findings"], "redundant_stage")], [(2, "deps")])

    def test_global_arg_used_by_stage_reference(self) -> None:
        text = (
            "ARG DEPS_STAGE=deps\n"
            "FROM python:3.12 AS deps\n"
            "RUN echo deps\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=${DEPS_STAGE} /x /x\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_heredoc_run_is_parsed(self) -> None:
        text = (
            "FROM python:3.12\n"
            "RUN <<EOF\n"
            "echo hello\n"
            "EOF\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        text = "FROM python:3.12\nCOPY requirements.txt .\nRUN echo \"unterminated\nRUN pip install flask\n"
        result = lintDockerfileMultistage(text)
        self.assertIn("missing_cache_mount", rules(result["findings"]))

    def test_empty_from_is_ignored(self) -> None:
        text = "FROM\nRUN echo hi\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["stages"][0]["image"], "")
        self.assertEqual(result["findings"], [])

    def test_stage_named_scratch(self) -> None:
        text = (
            "FROM alpine:3.19 AS scratch\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12\n"
            "COPY --from=scratch /app /app\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_scratch_stage_copy_from_scratch(self) -> None:
        text = "FROM scratch\nCOPY app /app\n"
        result = lintDockerfileMultistage(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["stages"][0]["image"], "scratch")

    def test_from_stage_index_reference_resolves(self) -> None:
        text = (
            "FROM python:3.12 AS first\nRUN echo one\n"
            "FROM python:3.12 AS second\nRUN echo two\n"
            "FROM python:3.12\nCOPY --from=1 /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "first")],
        )

    def test_out_of_range_from_index_is_external(self) -> None:
        text = (
            "FROM python:3.12 AS first\nRUN echo one\n"
            "FROM python:3.12\nCOPY --from=9 /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual([f.rule for f in result["findings"]], ["redundant_stage"])

    def test_run_mount_from_numeric_stage_index(self) -> None:
        text = (
            "FROM python:3.12 AS tools\nRUN echo tools\n"
            "FROM python:3.12\nRUN --mount=type=bind,from=0,target=/tools echo hi\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_copy_from_flag_with_space_form(self) -> None:
        text = (
            "FROM python:3.12 AS build\nRUN echo x\n"
            "FROM python:3.12\nCOPY --from build /x /x\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_multiple_stage_references_in_one_copy(self) -> None:
        text = (
            "FROM python:3.12 AS one\nRUN echo 1\n"
            "FROM python:3.12 AS two\nRUN echo 2\n"
            "FROM python:3.12\nCOPY --from=one --chown=1000:1000 /a /a\nCOPY --from=two /b /b\n"
        )
        self.assertEqual(lintDockerfileMultistage(text)["findings"], [])

    def test_repeated_stage_alias_names_are_independent(self) -> None:
        text = (
            "FROM python:3.12 AS app\n"
            "RUN echo one\n"
            "FROM python:3.12 AS app\n"
            "RUN echo two\n"
            "FROM python:3.12\n"
            "COPY --from=app /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        # Both stages are called ``app`` and the final stage reaches the last
        # declaration; the first one is unused.
        self.assertEqual(
            [(f.line, f.rule, f.stage) for f in result["findings"]],
            [(1, "redundant_stage", "app")],
        )
        self.assertEqual([s["used"] for s in result["stages"]], [False, True, True])

    def test_stage_alias_is_case_insensitive(self) -> None:
        text = (
            "FROM python:3.12 AS Builder\n"
            "RUN echo build\n"
            "FROM python:3.12\n"
            "COPY --from=BUILDER /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual([s["name"] for s in result["stages"]], ["builder", "stage-2"])
        self.assertEqual(result["findings"], [])

    def test_large_dockerfile_stays_deterministic(self) -> None:
        blocks = []
        for index in range(40):
            blocks.append(
                f"FROM python:3.12 AS s{index}\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n"
            )
        blocks.append("FROM python:3.12\nCOPY --from=s39 /x /x\n")
        text = "".join(blocks)
        first = lintDockerfileMultistage(text)
        second = lintDockerfileMultistage(text)
        self.assertEqual(first["findings"], second["findings"])
        self.assertEqual(first["summary"], second["summary"])
        self.assertGreater(len(first["findings"]), 0)

    def test_no_mutating_state_between_calls(self) -> None:
        first = lintDockerfileMultistage(GOOD)
        lintDockerfileMultistage("FROM python:3.12\nRUN pip install flask\n")
        second = lintDockerfileMultistage(GOOD)
        self.assertEqual(first, second)

    def test_summary_lists_stage_usage(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN echo build\n"
            "\n"
            "FROM python:3.12 AS unused\n"
            "RUN echo unused\n"
            "\n"
            "FROM python:3.12 AS final\n"
            "COPY --from=build /x /x\n"
        )
        result = lintDockerfileMultistage(text)
        self.assertEqual(
            [(s["name"], s["index"], s["line"], s["used"]) for s in result["stages"]],
            [("build", 0, 1, True), ("unused", 1, 4, False), ("final", 2, 7, True)],
        )
        self.assertEqual(result["final_stage"], "final")
        self.assertEqual([f.rule for f in result["findings"]], ["redundant_stage"])


if __name__ == "__main__":
    unittest.main()
