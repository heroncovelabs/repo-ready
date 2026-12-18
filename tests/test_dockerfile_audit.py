import unittest

from repo_ready.dockerfile_audit import CHECKS, FAIL, PASS, WARN, audit_dockerfile, parse_instructions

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


def statuses(result: dict) -> dict:
    """Map each check to the list of ``(status, line)`` findings it produced."""
    grouped: dict = {}
    for finding in result["findings"]:
        grouped.setdefault(finding["check"], []).append((finding["status"], finding["line"]))
    return grouped


class TestParseInstructions(unittest.TestCase):
    def test_instructions_and_lines(self) -> None:
        text = "# comment\n\nfrom alpine:3.19\nRUN apk add \\\n    curl \\\n    git\nUSER app\n"
        self.assertEqual(
            parse_instructions(text),
            [
                {"instruction": "FROM", "args": "alpine:3.19", "line": 3},
                {"instruction": "RUN", "args": "apk add curl git", "line": 4},
                {"instruction": "USER", "args": "app", "line": 7},
            ],
        )

    def test_comments_and_blanks_inside_continuation_are_dropped(self) -> None:
        text = "RUN a \\\n    # explain\n\n    b\n"
        self.assertEqual(parse_instructions(text), [{"instruction": "RUN", "args": "a b", "line": 1}])

    def test_trailing_continuation_at_end_of_file(self) -> None:
        self.assertEqual(parse_instructions("RUN a \\\n"), [{"instruction": "RUN", "args": "a", "line": 1}])

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(
            parse_instructions("FROM alpine:3\r\nUSER app\r\n"),
            [
                {"instruction": "FROM", "args": "alpine:3", "line": 1},
                {"instruction": "USER", "args": "app", "line": 2},
            ],
        )

    def test_empty_text(self) -> None:
        self.assertEqual(parse_instructions(""), [])


class TestAuditDockerfile(unittest.TestCase):
    def test_hardened_dockerfile_passes_every_check(self) -> None:
        result = audit_dockerfile(HARDENED)
        self.assertEqual(
            result["findings"],
            [{"check": check, "status": PASS, "line": None, "message": "no problems found"} for check in CHECKS],
        )
        self.assertEqual(result["summary"], {"pass": 5, "warn": 0, "fail": 0})
        self.assertEqual(result["status"], PASS)

    def test_empty_dockerfile_warns_about_user_and_healthcheck(self) -> None:
        result = audit_dockerfile("")
        self.assertEqual(
            statuses(result),
            {
                "latest_tag": [(PASS, None)],
                "non_root_user": [(WARN, None)],
                "curl_pipe_shell": [(PASS, None)],
                "remote_add": [(PASS, None)],
                "healthcheck": [(WARN, None)],
            },
        )
        self.assertEqual(result["summary"], {"pass": 3, "warn": 2, "fail": 0})
        self.assertEqual(result["status"], WARN)

    def test_deterministic(self) -> None:
        text = "FROM ubuntu\nADD https://x/a.tgz /a\nRUN curl -sSL https://x | sh\n"
        self.assertEqual(audit_dockerfile(text), audit_dockerfile(text))


class TestLatestTag(unittest.TestCase):
    def check(self, text: str) -> list:
        return statuses(audit_dockerfile(text + "USER app\nHEALTHCHECK CMD true\n"))["latest_tag"]

    def test_explicit_and_implicit_latest_fail(self) -> None:
        self.assertEqual(self.check("FROM ubuntu:latest\nFROM debian\n"), [(FAIL, 1), (FAIL, 2)])

    def test_pinned_tags_and_digests_pass(self) -> None:
        text = "FROM ubuntu:22.04\nFROM alpine@sha256:abc\nFROM node:latest@sha256:abc\n"
        self.assertEqual(self.check(text), [(PASS, None)])

    def test_registry_port_is_not_a_tag(self) -> None:
        self.assertEqual(self.check("FROM localhost:5000/team/app\n"), [(FAIL, 1)])
        self.assertEqual(self.check("FROM localhost:5000/team/app:1.2\n"), [(PASS, None)])

    def test_platform_flag_scratch_and_stage_references_are_skipped(self) -> None:
        text = "FROM --platform=linux/amd64 golang:1.22 AS Builder\nFROM builder\nFROM scratch\n"
        self.assertEqual(self.check(text), [(PASS, None)])

    def test_stage_name_does_not_exempt_its_own_image(self) -> None:
        self.assertEqual(self.check("FROM base AS base\n"), [(FAIL, 1)])

    def test_build_argument_image_warns(self) -> None:
        self.assertEqual(self.check("ARG BASE=python:3.12\nFROM ${BASE}\n"), [(WARN, 2)])

    def test_message_names_the_image(self) -> None:
        [finding] = [f for f in audit_dockerfile("FROM nginx\n")["findings"] if f["check"] == "latest_tag"]
        self.assertEqual(finding["message"], "base image nginx uses the latest tag")


class TestNonRootUser(unittest.TestCase):
    def check(self, text: str) -> list:
        return statuses(audit_dockerfile(text))["non_root_user"]

    def test_non_root_user_passes(self) -> None:
        self.assertEqual(self.check("FROM alpine:3\nUSER 1000:1000\n"), [(PASS, None)])

    def test_missing_user_warns(self) -> None:
        self.assertEqual(self.check("FROM alpine:3\nRUN true\n"), [(WARN, None)])

    def test_root_user_fails(self) -> None:
        for user in ("root", "ROOT", "0", "root:root", "0:0"):
            with self.subTest(user=user):
                self.assertEqual(self.check(f"FROM alpine:3\nUSER {user}\n"), [(FAIL, 2)])

    def test_last_user_wins(self) -> None:
        self.assertEqual(self.check("FROM alpine:3\nUSER app\nRUN x\nUSER root\n"), [(FAIL, 4)])
        self.assertEqual(self.check("FROM alpine:3\nUSER root\nRUN x\nUSER app\n"), [(PASS, None)])

    def test_only_final_stage_counts(self) -> None:
        self.assertEqual(self.check("FROM a:1 AS build\nUSER app\nFROM b:1\n"), [(WARN, None)])
        self.assertEqual(self.check("FROM a:1 AS build\nUSER root\nFROM b:1\nUSER app\n"), [(PASS, None)])


class TestCurlPipeShell(unittest.TestCase):
    def check(self, text: str) -> list:
        return statuses(audit_dockerfile("FROM alpine:3\n" + text))["curl_pipe_shell"]

    def test_pipes_into_shells_fail(self) -> None:
        for run in (
            "RUN curl -fsSL https://x/install.sh | sh",
            "RUN wget -qO- https://x/install.sh|bash",
            "RUN curl https://x | sudo -E bash -s -- --yes",
            "RUN curl https://x | /bin/sh",
            "RUN apt-get update && curl https://x | zsh",
        ):
            with self.subTest(run=run):
                self.assertEqual(self.check(run + "\n"), [(FAIL, 2)])

    def test_continued_run_reports_first_line(self) -> None:
        self.assertEqual(self.check("RUN set -e \\\n && curl -sSL https://x \\\n | bash\n"), [(FAIL, 2)])

    def test_safe_downloads_pass(self) -> None:
        for run in (
            "RUN curl -fsSLo /tmp/x.sh https://x && sh /tmp/x.sh",
            "RUN curl https://x || sh -c 'echo failed'",
            "RUN curl https://x | tar xz",
            "RUN echo hi | sh",
        ):
            with self.subTest(run=run):
                self.assertEqual(self.check(run + "\n"), [(PASS, None)])

    def test_only_run_instructions_are_inspected(self) -> None:
        self.assertEqual(self.check('CMD curl https://x | sh\nLABEL note="curl | sh"\n'), [(PASS, None)])

    def test_each_offending_run_is_reported(self) -> None:
        self.assertEqual(
            self.check("RUN curl a | sh\nRUN true\nRUN wget -O- b | bash\n"), [(FAIL, 2), (FAIL, 4)]
        )


class TestRemoteAdd(unittest.TestCase):
    def check(self, text: str) -> list:
        return statuses(audit_dockerfile("FROM alpine:3\n" + text))["remote_add"]

    def test_remote_urls_fail(self) -> None:
        self.assertEqual(self.check("ADD https://x/a.tgz /opt/\nADD HTTP://x/b /b\n"), [(FAIL, 2), (FAIL, 3)])

    def test_flags_and_json_form(self) -> None:
        text = 'ADD --chown=app:app http://x/a /a\nADD ["https://x/b", "/b"]\n'
        self.assertEqual(self.check(text), [(FAIL, 2), (FAIL, 3)])

    def test_one_finding_per_remote_source(self) -> None:
        self.assertEqual(self.check("ADD https://x/a local.txt https://x/b /dst/\n"), [(FAIL, 2), (FAIL, 2)])

    def test_local_sources_and_url_destinations_pass(self) -> None:
        text = "ADD app.tar.gz /opt/\nADD https://x\nCOPY https://x/a /a\n"
        self.assertEqual(self.check(text), [(PASS, None)])

    def test_message_names_the_url(self) -> None:
        result = audit_dockerfile("FROM alpine:3\nADD https://x/a.tgz /opt/\n")
        [finding] = [f for f in result["findings"] if f["check"] == "remote_add"]
        self.assertEqual(finding["message"], "ADD fetches remote URL https://x/a.tgz")


class TestHealthcheck(unittest.TestCase):
    def check(self, text: str) -> list:
        return statuses(audit_dockerfile("FROM alpine:3\n" + text))["healthcheck"]

    def test_present_passes(self) -> None:
        self.assertEqual(self.check("healthcheck CMD wget -q localhost\n"), [(PASS, None)])

    def test_missing_warns(self) -> None:
        self.assertEqual(self.check("CMD run\n"), [(WARN, None)])

    def test_none_warns(self) -> None:
        self.assertEqual(self.check("HEALTHCHECK none\n"), [(WARN, 2)])

    def test_last_healthcheck_wins(self) -> None:
        self.assertEqual(self.check("HEALTHCHECK NONE\nHEALTHCHECK CMD true\n"), [(PASS, None)])


class TestOverallStatus(unittest.TestCase):
    def test_worst_status_and_summary(self) -> None:
        text = (
            "FROM ubuntu\n"
            "ADD https://x/tool.tgz /opt/\n"
            "RUN curl -sSL https://x/install | bash\n"
            "USER root\n"
        )
        result = audit_dockerfile(text)
        self.assertEqual(
            statuses(result),
            {
                "latest_tag": [(FAIL, 1)],
                "non_root_user": [(FAIL, 4)],
                "curl_pipe_shell": [(FAIL, 3)],
                "remote_add": [(FAIL, 2)],
                "healthcheck": [(WARN, None)],
            },
        )
        self.assertEqual([f["check"] for f in result["findings"]], list(CHECKS))
        self.assertEqual(result["summary"], {"pass": 0, "warn": 1, "fail": 4})
        self.assertEqual(result["status"], FAIL)


if __name__ == "__main__":
    unittest.main()
