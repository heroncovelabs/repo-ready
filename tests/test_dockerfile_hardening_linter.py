import dataclasses
import json
import unittest

from repo_ready.dockerfile_hardening_linter import (
    ERROR,
    RULES,
    SECRET_NAME_PARTS,
    SEVERITIES,
    WARNING,
    HardeningFinding,
    lintDockerfileHardening,
)

HARDENED = """\
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
RUN pip install --no-cache-dir build
COPY . /src

FROM python:3.12-slim@sha256:0123456789abcdef
COPY --from=build /src /app
RUN useradd --create-home app
USER app
HEALTHCHECK --interval=30s CMD python -c "print('ok')"
CMD ["python", "-m", "app"]
"""


def summary(findings: list[HardeningFinding]) -> list[tuple[int, str, str]]:
    """Reduce findings to ``(line, rule, severity)`` triples in reported order."""
    return [(f.line, f.rule, f.severity) for f in findings]


def rules(findings: list[HardeningFinding]) -> list[str]:
    return [f.rule for f in findings]


def only(findings: list[HardeningFinding], rule: str) -> list[HardeningFinding]:
    return [f for f in findings if f.rule == rule]


class TestConstants(unittest.TestCase):
    def test_rule_identifiers_are_unique_and_named(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertEqual(
            set(RULES),
            {
                "unpinned_base_image",
                "secret_in_env",
                "secret_in_arg",
                "missing_non_root_user",
                "missing_healthcheck",
            },
        )

    def test_severities(self) -> None:
        self.assertEqual(SEVERITIES, (ERROR, WARNING))
        self.assertEqual(ERROR, "error")
        self.assertEqual(WARNING, "warning")

    def test_secret_name_parts_do_not_include_common_benign_words(self) -> None:
        self.assertNotIn("KEY", SECRET_NAME_PARTS)
        self.assertNotIn("PWD", SECRET_NAME_PARTS)
        self.assertIn("SECRET", SECRET_NAME_PARTS)
        self.assertIn("PASSWORD", SECRET_NAME_PARTS)
        self.assertIn("TOKEN", SECRET_NAME_PARTS)


class TestHardeningFinding(unittest.TestCase):
    def test_is_frozen(self) -> None:
        finding = HardeningFinding(1, "missing_healthcheck", WARNING, "m")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.line = 2  # type: ignore[misc]

    def test_equality_is_by_value(self) -> None:
        first = HardeningFinding(3, "secret_in_env", ERROR, "ENV passes secret API_KEY to the image")
        second = HardeningFinding(3, "secret_in_env", ERROR, "ENV passes secret API_KEY to the image")
        self.assertEqual(first, second)
        self.assertNotEqual(first, HardeningFinding(4, "secret_in_env", ERROR, first.message))

    def test_to_dict_is_json_serializable(self) -> None:
        finding = HardeningFinding(5, "unpinned_base_image", WARNING, "message")
        payload = finding.to_dict()
        self.assertEqual(
            payload,
            {"line": 5, "rule": "unpinned_base_image", "severity": "warning", "message": "message"},
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)


class TestCleanDockerfiles(unittest.TestCase):
    def test_hardened_dockerfile_has_no_findings(self) -> None:
        self.assertEqual(lintDockerfileHardening(HARDENED), [])

    def test_minimal_hardened_dockerfile_is_clean(self) -> None:
        text = "FROM alpine:3.19\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(lintDockerfileHardening(text), [])

    def test_empty_text_is_clean(self) -> None:
        self.assertEqual(lintDockerfileHardening(""), [])

    def test_comment_only_text_is_clean(self) -> None:
        self.assertEqual(lintDockerfileHardening("# syntax=docker/dockerfile:1\n\n# nothing here\n"), [])

    def test_whitespace_only_text_is_clean(self) -> None:
        self.assertEqual(lintDockerfileHardening("   \n\t\n  \n"), [])

    def test_text_without_from_has_no_findings(self) -> None:
        text = "ENV API_KEY=abc\nARG SECRET=x\nUSER root\n"
        self.assertEqual(lintDockerfileHardening(text), [])

    def test_result_is_deterministic(self) -> None:
        text = (
            "FROM ubuntu\n"
            "ENV API_KEY=abc\n"
            "ARG DB_PASSWORD=hunter2\n"
            "USER root\n"
        )
        first = lintDockerfileHardening(text)
        second = lintDockerfileHardening(text)
        self.assertEqual(first, second)
        self.assertEqual(summary(first), summary(second))


class TestInputHandling(unittest.TestCase):
    def test_non_string_text_raises_type_error(self) -> None:
        for value in (None, b"FROM alpine:3.19\n", 42, ["FROM alpine:3.19"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    lintDockerfileHardening(value)  # type: ignore[arg-type]

    def test_returns_list(self) -> None:
        self.assertIsInstance(lintDockerfileHardening(HARDENED), list)

    def test_keywords_are_case_insensitive(self) -> None:
        text = "from ubuntu\nenv API_KEY=abc\narg SECRET_TOKEN=xyz\nuser root\nhealthcheck none\n"
        self.assertEqual(
            summary(lintDockerfileHardening(text)),
            [
                (1, "unpinned_base_image", WARNING),
                (2, "secret_in_env", ERROR),
                (3, "secret_in_arg", ERROR),
                (4, "missing_non_root_user", ERROR),
                (5, "missing_healthcheck", WARNING),
            ],
        )

    def test_leading_and_trailing_whitespace_is_ignored(self) -> None:
        text = "  FROM ubuntu  \n\tUSER root\t\n  HEALTHCHECK NONE  \n"
        self.assertEqual(
            summary(lintDockerfileHardening(text)),
            [
                (1, "unpinned_base_image", WARNING),
                (2, "missing_non_root_user", ERROR),
                (3, "missing_healthcheck", WARNING),
            ],
        )

    def test_crlf_line_endings(self) -> None:
        text = "FROM ubuntu\r\nUSER root\r\nHEALTHCHECK NONE\r\n"
        self.assertEqual(
            summary(lintDockerfileHardening(text)),
            [
                (1, "unpinned_base_image", WARNING),
                (2, "missing_non_root_user", ERROR),
                (3, "missing_healthcheck", WARNING),
            ],
        )

    def test_trailing_continuation_at_end_of_file(self) -> None:
        text = "FROM alpine:3.19\nUSER app\nHEALTHCHECK CMD true \\\n"
        self.assertEqual(lintDockerfileHardening(text), [])


class TestLogicalLines(unittest.TestCase):
    def test_continuation_is_joined_and_reports_first_line(self) -> None:
        text = (
            "FROM alpine:3.19\n"
            "ENV API_KEY=abc \\\n"
            "    DB_PASSWORD=hunter2\n"
            "USER app\n"
            "HEALTHCHECK CMD true\n"
        )
        self.assertEqual(
            summary(lintDockerfileHardening(text)),
            [(2, "secret_in_env", ERROR), (2, "secret_in_env", ERROR)],
        )

    def test_comments_and_blanks_inside_continuation_are_dropped(self) -> None:
        text = (
            "FROM alpine:3.19\n"
            "ENV API_KEY=abc \\\n"
            "    # explain\n"
            "\n"
            "    DB_PASSWORD=xyz\n"
            "USER app\n"
            "HEALTHCHECK CMD true\n"
        )
        findings = lintDockerfileHardening(text)
        self.assertEqual(summary(findings), [(2, "secret_in_env", ERROR), (2, "secret_in_env", ERROR)])
        self.assertEqual({f.message for f in findings}, {
            "ENV passes secret API_KEY to the image",
            "ENV passes secret DB_PASSWORD to the image",
        })

    def test_comment_content_is_not_linted(self) -> None:
        text = "FROM alpine:3.19\n# ENV API_KEY=abc\n# USER root\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(lintDockerfileHardening(text), [])

    def test_line_numbers_count_comments_and_blanks(self) -> None:
        text = "# header\n\nFROM ubuntu\n\n# note\nUSER root\n"
        self.assertEqual(
            [(f.line, f.rule) for f in lintDockerfileHardening(text)],
            [
                (3, "unpinned_base_image"),
                (3, "missing_healthcheck"),
                (6, "missing_non_root_user"),
            ],
        )

    def test_healthcheck_command_continued_on_next_line(self) -> None:
        text = (
            "FROM alpine:3.19\n"
            "USER app\n"
            "HEALTHCHECK --interval=30s \\\n"
            "  CMD curl -f http://localhost/ || exit 1\n"
        )
        self.assertEqual(lintDockerfileHardening(text), [])

    def test_healthcheck_none_continued_on_next_line(self) -> None:
        text = "FROM alpine:3.19\nUSER app\nHEALTHCHECK \\\n  NONE\n"
        self.assertEqual(summary(lintDockerfileHardening(text)), [(3, "missing_healthcheck", WARNING)])


class TestUnpinnedBaseImage(unittest.TestCase):
    def check(self, text: str) -> list[tuple[int, str, str]]:
        text = text + "USER app\nHEALTHCHECK CMD true\n"
        return summary(only(lintDockerfileHardening(text), "unpinned_base_image"))

    def test_implicit_and_explicit_latest_warn(self) -> None:
        self.assertEqual(
            self.check("FROM ubuntu\nFROM python:latest\nFROM debian:latest\n"),
            [
                (1, "unpinned_base_image", WARNING),
                (2, "unpinned_base_image", WARNING),
                (3, "unpinned_base_image", WARNING),
            ],
        )

    def test_latest_is_case_insensitive(self) -> None:
        self.assertEqual(self.check("FROM python:LATEST\n"), [(1, "unpinned_base_image", WARNING)])

    def test_tagged_images_pass(self) -> None:
        text = (
            "FROM python:3.12\n"
            "FROM python:3.12-slim\n"
            "FROM python:3\n"
            "FROM ubuntu:22.04\n"
            "FROM golang:1.22-alpine\n"
            "FROM ghcr.io/team/app:1.2\n"
        )
        self.assertEqual(self.check(text), [])

    def test_digest_pins_the_image(self) -> None:
        text = "FROM alpine@sha256:abc\nFROM python:latest@sha256:abc\nFROM python:3.12@sha256:abc\n"
        self.assertEqual(self.check(text), [])

    def test_registry_port_is_not_a_tag(self) -> None:
        self.assertEqual(self.check("FROM localhost:5000/team/app\n"), [(1, "unpinned_base_image", WARNING)])
        self.assertEqual(self.check("FROM localhost:5000/team/app:1.2\n"), [])

    def test_scratch_is_skipped(self) -> None:
        self.assertEqual(self.check("FROM scratch\n"), [])
        self.assertEqual(self.check("FROM scratch AS empty\n"), [])

    def test_platform_and_other_flags_are_skipped(self) -> None:
        text = (
            "FROM --platform=linux/amd64 golang:1.22 AS builder\n"
            "FROM --platform=$BUILDPLATFORM node:20 AS web\n"
        )
        self.assertEqual(self.check(text), [])

    def test_stage_reference_is_skipped(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "RUN pip install app\n"
            "FROM build AS test\n"
            "FROM build\n"
        )
        self.assertEqual(self.check(text), [])

    def test_stage_reference_is_case_insensitive(self) -> None:
        text = "FROM python:3.12 AS Builder\nFROM builder\n"
        self.assertEqual(self.check(text), [])

    def test_stage_name_does_not_exempt_its_own_image(self) -> None:
        self.assertEqual(self.check("FROM base AS base\n"), [(1, "unpinned_base_image", WARNING)])

    def test_every_stage_is_checked(self) -> None:
        text = "FROM alpine:3.19 AS build\nFROM ubuntu AS final\n"
        self.assertEqual(self.check(text), [(2, "unpinned_base_image", WARNING)])

    def test_message_names_the_image(self) -> None:
        findings = lintDockerfileHardening("FROM ubuntu\nUSER app\nHEALTHCHECK CMD true\n")
        [finding] = only(findings, "unpinned_base_image")
        self.assertEqual(finding.message, "base image ubuntu has no tag (implicit latest)")
        [finding] = only(
            lintDockerfileHardening("FROM python:latest\nUSER app\nHEALTHCHECK CMD true\n"),
            "unpinned_base_image",
        )
        self.assertEqual(finding.message, "base image python:latest uses the latest tag")
        [finding] = only(
            lintDockerfileHardening("FROM python\nUSER app\nHEALTHCHECK CMD true\n"),
            "unpinned_base_image",
        )
        self.assertEqual(finding.message, "base image python has no tag (implicit latest)")

    def test_message_never_echoes_a_build_argument_value(self) -> None:
        text = "ARG BASE=registry.example/secretname:1\nFROM ${BASE}\nUSER app\nHEALTHCHECK CMD true\n"
        findings = only(lintDockerfileHardening(text), "unpinned_base_image")
        self.assertEqual(findings, [])

    def test_build_argument_image_resolved_from_default(self) -> None:
        pinned = "ARG BASE=python:3.12-slim\nFROM ${BASE}\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(self.check_no_tail(pinned), [])
        floating = "ARG BASE=ubuntu\nFROM $BASE\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(
            self.check_no_tail(floating),
            [(2, "unpinned_base_image", WARNING)],
        )

    def check_no_tail(self, text: str) -> list[tuple[int, str, str]]:
        return summary(only(lintDockerfileHardening(text), "unpinned_base_image"))

    def test_build_argument_default_forms(self) -> None:
        for arg in ("ARG BASE=python:3.12", "ARG BASE='python:3.12'", 'ARG BASE="python:3.12"'):
            with self.subTest(arg=arg):
                text = f"{arg}\nFROM ${{BASE}}\nUSER app\nHEALTHCHECK CMD true\n"
                self.assertEqual(self.check_no_tail(text), [])

    def test_unresolved_build_argument_is_skipped(self) -> None:
        text = "ARG BASE\nFROM $BASE\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(self.check_no_tail(text), [])
        text = "ARG BASE\nFROM ${BASE:-python:3.12}\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(self.check_no_tail(text), [])
        text = "ARG BASE\nFROM ${BASE:-ubuntu}\nUSER app\nHEALTHCHECK CMD true\n"
        self.assertEqual(self.check_no_tail(text), [(2, "unpinned_base_image", WARNING)])

    def test_arg_after_first_from_does_not_resolve_further_froms(self) -> None:
        text = (
            "FROM python:3.12 AS build\n"
            "ARG BASE=ubuntu\n"
            "FROM $BASE\n"
            "USER app\n"
            "HEALTHCHECK CMD true\n"
        )
        self.assertEqual(self.check_no_tail(text), [])

    def test_only_from_instructions_are_inspected(self) -> None:
        text = (
            "FROM alpine:3.19\n"
            "LABEL image=ubuntu\n"
            "ENV BASE_IMAGE=ubuntu\n"
            "USER app\n"
            "HEALTHCHECK CMD true\n"
        )
        self.assertEqual(self.check_no_tail(text), [])


class TestSecretInEnv(unittest.TestCase):
    def check(self, env_lines: str) -> list[tuple[int, str, str]]:
        text = "FROM alpine:3.19\n" + env_lines + "USER app\nHEALTHCHECK CMD true\n"
        return summary(only(lintDockerfileHardening(text), "secret_in_env"))

    def test_secret_keys_fail(self) -> None:
        text = (
            "ENV API_KEY=abc123\n"
            "ENV DB_PASSWORD=hunter2\n"
            "ENV GITHUB_TOKEN=ghp_abc\n"
            "ENV AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI\n"
            "ENV PRIVATE_KEY=deadbeef\n"
        )
        self.assertEqual(
            self.check(text),
            [
                (2, "secret_in_env", ERROR),
                (3, "secret_in_env", ERROR),
                (4, "secret_in_env", ERROR),
                (5, "secret_in_env", ERROR),
                (6, "secret_in_env", ERROR),
            ],
        )

    def test_key_spellings_are_recognised(self) -> None:
        for line in (
            "ENV secret=abc",
            "ENV mySecret=abc",
            "ENV apiKey=abc",
            "ENV APIKEY=abc",
            "ENV PRIVATEKEY=abc",
            "ENV db-password=abc",
            "ENV CREDENTIALS=abc",
            "ENV MY_TOKEN=abc",
        ):
            with self.subTest(line=line):
                self.assertEqual(self.check(line + "\n"), [(2, "secret_in_env", ERROR)])

    def test_benign_keys_pass(self) -> None:
        text = (
            "ENV NODE_ENV=production\n"
            "ENV PATH=/usr/local/bin\n"
            "ENV KEY=value\n"
            "ENV APP_NAME=my-app\n"
            "ENV DATABASE_URL=postgres://user@host/db\n"
            "ENV SIGNING_KEY_LOCATION=/etc/key\n"
            "ENV PWD=/app\n"
        )
        self.assertEqual(self.check(text), [])

    def test_legacy_space_form(self) -> None:
        self.assertEqual(self.check("ENV API_KEY abc123\n"), [(2, "secret_in_env", ERROR)])
        self.assertEqual(self.check('ENV API_KEY "abc 123"\n'), [(2, "secret_in_env", ERROR)])
        self.assertEqual(self.check("ENV API_KEY 'abc 123'\n"), [(2, "secret_in_env", ERROR)])
        self.assertEqual(self.check("ENV API_KEY abc def\n"), [(2, "secret_in_env", ERROR)])

    def test_multiple_assignments_on_one_line(self) -> None:
        self.assertEqual(
            self.check("ENV NODE_ENV=production API_KEY=abc DB_PASSWORD=xyz\n"),
            [(2, "secret_in_env", ERROR), (2, "secret_in_env", ERROR)],
        )
        self.assertEqual(self.check("ENV NODE_ENV=production APP_NAME=demo\n"), [])

    def test_quoted_values_with_spaces(self) -> None:
        self.assertEqual(
            self.check('ENV API_KEY="abc def" NODE_ENV=production\n'),
            [(2, "secret_in_env", ERROR)],
        )
        self.assertEqual(self.check('ENV API_KEY="abc def" SECRET="x y"\n'), [
            (2, "secret_in_env", ERROR),
            (2, "secret_in_env", ERROR),
        ])

    def test_empty_and_placeholder_values_pass(self) -> None:
        text = (
            "ENV API_KEY=\n"
            "ENV API_KEY=changeme\n"
            "ENV API_KEY=CHANGE_ME\n"
            "ENV API_KEY=dummy-value\n"
            "ENV API_KEY=fill_me_in\n"
            "ENV API_KEY=your-token-here\n"
            "ENV API_KEY=placeholder\n"
            "ENV API_KEY=<api-key>\n"
            "ENV API_KEY=xxxx\n"
            "ENV API_KEY=${OTHER}\n"
            "ENV API_KEY=$OTHER\n"
        )
        self.assertEqual(self.check(text), [])

    def test_bare_reference_is_placeholder_but_concrete_value_fails(self) -> None:
        self.assertEqual(self.check("ENV API_KEY=${OTHER}\n"), [])
        self.assertEqual(self.check("ENV API_KEY=${OTHER}/fixed\n"), [(2, "secret_in_env", ERROR)])
        self.assertEqual(self.check("ENV API_KEY=prefix-${OTHER}\n"), [(2, "secret_in_env", ERROR)])

    def test_json_form_is_ignored(self) -> None:
        self.assertEqual(self.check('ENV ["API_KEY=abc"]\n'), [])

    def test_message_names_key_but_not_value(self) -> None:
        findings = lintDockerfileHardening(
            "FROM alpine:3.19\nENV API_KEY=super-secret-value-123\nUSER app\nHEALTHCHECK CMD true\n"
        )
        [finding] = only(findings, "secret_in_env")
        self.assertEqual(finding.message, "ENV passes secret API_KEY to the image")
        self.assertNotIn("super-secret-value-123", finding.message)

    def test_empty_instruction_is_ignored(self) -> None:
        self.assertEqual(self.check("ENV\n"), [])


class TestSecretInArg(unittest.TestCase):
    def check(self, arg_lines: str) -> list[tuple[int, str, str]]:
        text = "FROM alpine:3.19\n" + arg_lines + "USER app\nHEALTHCHECK CMD true\n"
        return summary(only(lintDockerfileHardening(text), "secret_in_arg"))

    def test_secret_defaults_fail(self) -> None:
        text = "ARG API_KEY=abc123\nARG DB_PASSWORD=hunter2\nARG GITHUB_TOKEN=ghp_abc\n"
        self.assertEqual(
            self.check(text),
            [
                (2, "secret_in_arg", ERROR),
                (3, "secret_in_arg", ERROR),
                (4, "secret_in_arg", ERROR),
            ],
        )

    def test_secret_declarations_without_default_pass(self) -> None:
        text = "ARG API_KEY\nARG DB_PASSWORD\nARG GITHUB_TOKEN\n"
        self.assertEqual(self.check(text), [])

    def test_empty_default_passes(self) -> None:
        self.assertEqual(self.check("ARG API_KEY=\n"), [])

    def test_placeholder_default_passes(self) -> None:
        text = "ARG API_KEY=changeme\nARG DB_PASSWORD=<password>\nARG GITHUB_TOKEN=${TOKEN}\n"
        self.assertEqual(self.check(text), [])

    def test_quoted_default_is_unwrapped(self) -> None:
        self.assertEqual(self.check('ARG API_KEY="changeme"\n'), [])
        self.assertEqual(self.check("ARG API_KEY='abc 123'\n"), [(2, "secret_in_arg", ERROR)])

    def test_non_secret_args_pass_with_any_default(self) -> None:
        text = "ARG VERSION=1.2.3\nARG PWD=/app\nARG KEY=value\nARG NODE_ENV=production\n"
        self.assertEqual(self.check(text), [])

    def test_several_args_on_one_line(self) -> None:
        self.assertEqual(
            self.check("ARG VERSION=1.2.3 API_KEY=abc\n"),
            [(2, "secret_in_arg", ERROR)],
        )

    def test_unknown_name_without_default_is_ignored(self) -> None:
        self.assertEqual(self.check("ARG 123=abc\n"), [])

    def test_global_and_stage_args_are_both_checked(self) -> None:
        text = (
            "ARG API_KEY=abc\n"
            "FROM alpine:3.19\n"
            "ARG DB_PASSWORD=xyz\n"
            "USER app\n"
            "HEALTHCHECK CMD true\n"
        )
        self.assertEqual(
            summary(only(lintDockerfileHardening(text), "secret_in_arg")),
            [(1, "secret_in_arg", ERROR), (3, "secret_in_arg", ERROR)],
        )

    def test_message_names_key_but_not_value(self) -> None:
        findings = lintDockerfileHardening(
            "FROM alpine:3.19\nARG API_KEY=super-secret-value-123\nUSER app\nHEALTHCHECK CMD true\n"
        )
        [finding] = only(findings, "secret_in_arg")
        self.assertEqual(finding.message, "ARG declares secret API_KEY with a default value")
        self.assertNotIn("super-secret-value-123", finding.message)


class TestMissingNonRootUser(unittest.TestCase):
    def check(self, text: str) -> list[tuple[int, str, str]]:
        return summary(only(lintDockerfileHardening(text + "HEALTHCHECK CMD true\n"), "missing_non_root_user"))

    def test_missing_user_fails_on_final_from_line(self) -> None:
        self.assertEqual(self.check("FROM alpine:3.19\nRUN true\n"), [(1, "missing_non_root_user", ERROR)])
        self.assertEqual(
            self.check("FROM alpine:3.19 AS build\nUSER app\nFROM alpine:3.19\n"),
            [(3, "missing_non_root_user", ERROR)],
        )

    def test_root_user_fails_on_its_line(self) -> None:
        for user in ("root", "ROOT", "Root", "0", "root:root", "0:0", "root:0", "0:root", ""):
            with self.subTest(user=user):
                self.assertEqual(
                    self.check(f"FROM alpine:3.19\nUSER {user}\n"),
                    [(2, "missing_non_root_user", ERROR)],
                )

    def test_non_root_users_pass(self) -> None:
        for user in ("app", "APP", "1000", "1000:1000", "app:app", "node", "65532:65532"):
            with self.subTest(user=user):
                self.assertEqual(self.check(f"FROM alpine:3.19\nUSER {user}\n"), [])

    def test_last_user_wins(self) -> None:
        self.assertEqual(
            self.check("FROM alpine:3.19\nUSER app\nUSER root\n"),
            [(3, "missing_non_root_user", ERROR)],
        )
        self.assertEqual(self.check("FROM alpine:3.19\nUSER root\nUSER app\n"), [])

    def test_only_final_stage_counts(self) -> None:
        self.assertEqual(self.check("FROM alpine:3.19 AS build\nUSER root\nFROM alpine:3.19\nUSER app\n"), [])
        self.assertEqual(
            self.check("FROM alpine:3.19 AS build\nUSER app\nFROM alpine:3.20\n"),
            [(3, "missing_non_root_user", ERROR)],
        )

    def test_message(self) -> None:
        findings = lintDockerfileHardening("FROM alpine:3.19\nUSER root\nHEALTHCHECK CMD true\n")
        [finding] = only(findings, "missing_non_root_user")
        self.assertEqual(finding.message, "final stage runs as root: USER root")
        findings = lintDockerfileHardening("FROM alpine:3.19\nHEALTHCHECK CMD true\n")
        [finding] = only(findings, "missing_non_root_user")
        self.assertEqual(finding.message, "final stage has no USER instruction and runs as root")


class TestMissingHealthcheck(unittest.TestCase):
    def check(self, text: str) -> list[tuple[int, str, str]]:
        return summary(only(lintDockerfileHardening(text + "USER app\n"), "missing_healthcheck"))

    def test_missing_healthcheck_warns_on_final_from_line(self) -> None:
        self.assertEqual(self.check("FROM alpine:3.19\nRUN true\n"), [(1, "missing_healthcheck", WARNING)])
        self.assertEqual(
            self.check("FROM alpine:3.19 AS build\nHEALTHCHECK CMD true\nFROM alpine:3.19\n"),
            [(3, "missing_healthcheck", WARNING)],
        )

    def test_healthcheck_none_warns_on_its_line(self) -> None:
        self.assertEqual(self.check("FROM alpine:3.19\nHEALTHCHECK NONE\n"), [(2, "missing_healthcheck", WARNING)])
        self.assertEqual(self.check("FROM alpine:3.19\nhealthcheck none\n"), [(2, "missing_healthcheck", WARNING)])

    def test_present_healthcheck_passes(self) -> None:
        self.assertEqual(self.check("FROM alpine:3.19\nHEALTHCHECK CMD true\n"), [])
        self.assertEqual(self.check("FROM alpine:3.19\nHEALTHCHECK --interval=30s CMD true\n"), [])

    def test_last_healthcheck_wins(self) -> None:
        self.assertEqual(
            self.check("FROM alpine:3.19\nHEALTHCHECK NONE\nHEALTHCHECK CMD true\n"),
            [],
        )
        self.assertEqual(
            self.check("FROM alpine:3.19\nHEALTHCHECK CMD true\nHEALTHCHECK NONE\n"),
            [(3, "missing_healthcheck", WARNING)],
        )

    def test_only_final_stage_counts(self) -> None:
        self.assertEqual(
            self.check("FROM alpine:3.19 AS build\nHEALTHCHECK NONE\nFROM alpine:3.19\nHEALTHCHECK CMD true\n"),
            [],
        )

    def test_message(self) -> None:
        findings = lintDockerfileHardening("FROM alpine:3.19\nUSER app\n")
        [finding] = only(findings, "missing_healthcheck")
        self.assertEqual(finding.message, "final stage has no HEALTHCHECK instruction")
        findings = lintDockerfileHardening("FROM alpine:3.19\nUSER app\nHEALTHCHECK NONE\n")
        [finding] = only(findings, "missing_healthcheck")
        self.assertEqual(finding.message, "HEALTHCHECK is disabled with NONE")


class TestOrderingAndCombination(unittest.TestCase):
    def test_findings_are_sorted_by_line_then_rule_order(self) -> None:
        text = (
            "FROM ubuntu\n"
            "ENV API_KEY=abc\n"
            "ENV NODE_ENV=production\n"
            "ARG DB_PASSWORD=xyz\n"
            "USER root\n"
            "HEALTHCHECK NONE\n"
        )
        findings = lintDockerfileHardening(text)
        self.assertEqual(
            summary(findings),
            [
                (1, "unpinned_base_image", WARNING),
                (2, "secret_in_env", ERROR),
                (4, "secret_in_arg", ERROR),
                (5, "missing_non_root_user", ERROR),
                (6, "missing_healthcheck", WARNING),
            ],
        )
        keys = [(f.line, RULES.index(f.rule)) for f in findings]
        self.assertEqual(keys, sorted(keys))

    def test_rules_on_the_same_line_follow_rules_order(self) -> None:
        findings = lintDockerfileHardening("FROM ubuntu\n")
        self.assertEqual(
            summary(findings),
            [
                (1, "unpinned_base_image", WARNING),
                (1, "missing_non_root_user", ERROR),
                (1, "missing_healthcheck", WARNING),
            ],
        )
        keys = [(f.line, RULES.index(f.rule)) for f in findings]
        self.assertEqual(keys, sorted(keys))

    def test_all_five_rules_can_fire_together(self) -> None:
        text = (
            "FROM ubuntu\n"
            "ENV API_KEY=abc\n"
            "ARG DB_PASSWORD=xyz\n"
            "USER root\n"
            "HEALTHCHECK NONE\n"
        )
        findings = lintDockerfileHardening(text)
        self.assertEqual(
            summary(findings),
            [
                (1, "unpinned_base_image", WARNING),
                (2, "secret_in_env", ERROR),
                (3, "secret_in_arg", ERROR),
                (4, "missing_non_root_user", ERROR),
                (5, "missing_healthcheck", WARNING),
            ],
        )
        self.assertEqual(set(rules(findings)), set(RULES))

    def test_secret_values_are_never_echoed(self) -> None:
        secret = "s3cr3t-value-should-not-leak"
        text = (
            "FROM python:3.12\n"
            f"ENV API_KEY={secret}\n"
            f"ARG DB_PASSWORD={secret}\n"
            "USER app\n"
            "HEALTHCHECK CMD true\n"
        )
        findings = lintDockerfileHardening(text)
        self.assertEqual(rules(findings), ["secret_in_env", "secret_in_arg"])
        for finding in findings:
            self.assertNotIn(secret, finding.message)

    def test_dockerfile_with_only_benign_instructions_has_no_findings(self) -> None:
        text = (
            "FROM python:3.12-slim AS builder\n"
            "ARG VERSION=1.0\n"
            "ENV NODE_ENV=production\n"
            "ENV API_KEY=changeme\n"
            "RUN echo build \\\n"
            "    && echo done\n"
            "USER app\n"
            "HEALTHCHECK --interval=30s CMD curl -fsS http://localhost/ || exit 1\n"
            "FROM builder\n"
            "USER 10001:10001\n"
            "HEALTHCHECK CMD true\n"
        )
        self.assertEqual(lintDockerfileHardening(text), [])

    def test_scratch_stage_is_still_checked_for_user_and_healthcheck(self) -> None:
        self.assertEqual(
            summary(lintDockerfileHardening("FROM scratch\n")),
            [
                (1, "missing_non_root_user", ERROR),
                (1, "missing_healthcheck", WARNING),
            ],
        )
        self.assertEqual(
            lintDockerfileHardening("FROM scratch\nUSER 65532:65532\nHEALTHCHECK NONE\n")[0].rule,
            "missing_healthcheck",
        )


if __name__ == "__main__":
    unittest.main()
