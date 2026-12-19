import unittest

from repo_ready.docker_base_image_auditor import RULES, DockerFinding, audit_dockerfile

DIGEST = "sha256:" + "ab" * 32


def rules(findings: list[DockerFinding]) -> list[str]:
    return [finding.rule for finding in findings]


def audit(text: str) -> list[DockerFinding]:
    return audit_dockerfile("Dockerfile", text)


def eol_messages(text: str) -> list[str]:
    return [finding.message for finding in audit(text) if finding.rule == "eol_base_image"]


class TestCleanDockerfiles(unittest.TestCase):
    def test_empty_and_comment_only_text_has_no_findings(self) -> None:
        self.assertEqual(audit(""), [])
        self.assertEqual(audit("# syntax=docker/dockerfile:1\n\n# nothing here\n"), [])

    def test_pinned_supported_image_with_non_root_user_is_clean(self) -> None:
        text = f"FROM python:3.12-slim@{DIGEST}\nRUN pip install app\nUSER app\n"
        self.assertEqual(audit(text), [])

    def test_scratch_and_stage_references_are_skipped(self) -> None:
        text = (
            f"FROM golang:1.22@{DIGEST} AS build\n"
            "RUN go build -o /app\n"
            "FROM scratch AS base\n"
            "FROM build\n"
            "USER 65532:65532\n"
        )
        self.assertEqual(audit(text), [])

    def test_unresolved_build_argument_image_is_skipped(self) -> None:
        text = "ARG BASE\nFROM $BASE\nFROM ${OTHER:-python:3.8}\nUSER app\n"
        self.assertEqual(audit(text), [])


class TestEolBaseImages(unittest.TestCase):
    def test_eol_releases_are_errors(self) -> None:
        for image in (
            "debian:buster",
            "debian:stretch-slim",
            "debian:10",
            "debian:9.13",
            "ubuntu:18.04",
            "ubuntu:20.04",
            "ubuntu:focal-20240101",
            "ubuntu:bionic",
            "python:3.8",
            "python:3.9.18-slim-bookworm",
            "node:14",
            "node:16.20.2-bullseye",
            "node:18-slim",
            "alpine:3.14",
            "alpine:3.15.11",
            "alpine:3.16",
            "alpine:3.17.7",
        ):
            with self.subTest(image=image):
                findings = audit(f"FROM {image}@{DIGEST}\nUSER app\n")
                self.assertEqual(rules(findings), ["eol_base_image"])
                self.assertEqual(findings[0].severity, "error")
                self.assertIn(f"base image {image}@{DIGEST} is end-of-life", findings[0].message)

    def test_supported_releases_are_not_eol(self) -> None:
        for image in (
            "debian:bookworm",
            "debian:12",
            "ubuntu:22.04",
            "ubuntu:24.04",
            "python:3",
            "python:3.10",
            "python:3.80",
            "node:20",
            "node:22-alpine",
            "alpine:3.18",
            "alpine:3.2",
            "golang:1.18",
            "redis:7-bookworm",
        ):
            with self.subTest(image=image):
                self.assertEqual(eol_messages(f"FROM {image}@{DIGEST}\n"), [])

    def test_variant_suffixes_are_checked(self) -> None:
        self.assertEqual(
            eol_messages(f"FROM python:3.12-buster@{DIGEST}\n"),
            [f"base image python:3.12-buster@{DIGEST} is end-of-life (debian buster)"],
        )
        self.assertEqual(
            eol_messages(f"FROM node:20-alpine3.16@{DIGEST}\n"),
            [f"base image node:20-alpine3.16@{DIGEST} is end-of-life (alpine 3.16)"],
        )
        self.assertEqual(eol_messages(f"FROM node:20-alpine3.19@{DIGEST}\n"), [])

    def test_all_reasons_are_listed_once(self) -> None:
        self.assertEqual(
            eol_messages(f"FROM python:3.9-alpine3.17@{DIGEST}\n"),
            [f"base image python:3.9-alpine3.17@{DIGEST} is end-of-life (python 3.9, alpine 3.17)"],
        )
        self.assertEqual(
            eol_messages(f"FROM debian:buster-buster@{DIGEST}\n"),
            [f"base image debian:buster-buster@{DIGEST} is end-of-life (debian buster)"],
        )

    def test_registry_paths_and_case_are_normalised(self) -> None:
        for image in (
            "docker.io/library/python:3.8",
            "public.ecr.aws/docker/library/node:16",
            "localhost:5000/Ubuntu:18.04",
        ):
            with self.subTest(image=image):
                self.assertEqual(len(eol_messages(f"FROM {image}@{DIGEST}\n")), 1)

    def test_version_numbers_only_apply_to_their_own_image(self) -> None:
        self.assertEqual(eol_messages(f"FROM postgres:14@{DIGEST}\n"), [])
        self.assertEqual(eol_messages(f"FROM ruby:3.8@{DIGEST}\n"), [])


class TestFloatingTagsAndDigests(unittest.TestCase):
    def test_explicit_and_implicit_latest_without_digest(self) -> None:
        for image in ("nginx", "nginx:latest", "ghcr.io/org/app:LATEST"):
            with self.subTest(image=image):
                findings = audit(f"FROM {image}\nUSER app\n")
                self.assertEqual(rules(findings), ["latest_tag", "missing_digest"])
                self.assertEqual({finding.severity for finding in findings}, {"warning"})
                self.assertEqual(findings[0].message, f"base image {image} floats on the latest tag")
                self.assertEqual(findings[1].message, f"base image {image} is not pinned by digest")

    def test_digest_pins_latest(self) -> None:
        self.assertEqual(audit(f"FROM nginx:latest@{DIGEST}\nUSER app\n"), [])
        self.assertEqual(audit(f"FROM nginx@{DIGEST}\nUSER app\n"), [])

    def test_specific_tag_without_digest(self) -> None:
        self.assertEqual(rules(audit("FROM nginx:1.27\nUSER app\n")), ["missing_digest"])

    def test_registry_port_is_not_a_tag(self) -> None:
        self.assertEqual(
            rules(audit("FROM localhost:5000/app\nUSER app\n")), ["latest_tag", "missing_digest"]
        )

    def test_flags_are_ignored(self) -> None:
        findings = audit("FROM --platform=$BUILDPLATFORM node:18 AS deps\nUSER node\n")
        self.assertEqual(rules(findings), ["eol_base_image", "missing_digest"])
        self.assertEqual(findings[0].message, "base image node:18 is end-of-life (node 18)")


class TestBuildArguments(unittest.TestCase):
    def test_global_arg_defaults_are_resolved(self) -> None:
        text = 'ARG VERSION=3.8\nARG IMAGE="python"\nFROM ${IMAGE}:$VERSION-slim\nUSER app\n'
        findings = audit(text)
        self.assertEqual(rules(findings), ["eol_base_image", "missing_digest"])
        self.assertEqual(findings[0].message, "base image python:3.8-slim is end-of-life (python 3.8)")

    def test_multiple_defaults_on_one_arg(self) -> None:
        findings = audit("ARG NAME=node TAG=16\nFROM $NAME:$TAG\nUSER node\n")
        self.assertEqual(rules(findings), ["eol_base_image", "missing_digest"])

    def test_args_inside_a_stage_are_not_global(self) -> None:
        text = f"FROM alpine:3.20@{DIGEST}\nARG BASE=python:3.8\nFROM $BASE\nUSER app\n"
        self.assertEqual(audit(text), [])


class TestRootUser(unittest.TestCase):
    def test_missing_user_warns_on_final_from_line(self) -> None:
        text = f"FROM golang:1.22@{DIGEST} AS build\nUSER builder\n\nFROM gcr.io/distroless/static@{DIGEST}\n"
        self.assertEqual(
            audit(text),
            [
                DockerFinding(
                    "Dockerfile",
                    4,
                    "root_user",
                    "warning",
                    "final stage has no USER directive and runs as root by default",
                )
            ],
        )

    def test_explicit_root_users_are_errors(self) -> None:
        for user in ("root", "ROOT", "0", "0:0", "root:root"):
            with self.subTest(user=user):
                findings = audit(f"FROM alpine:3.20@{DIGEST}\nUSER app\nRUN id\nuser {user}\n")
                self.assertEqual(
                    findings,
                    [DockerFinding("Dockerfile", 4, "root_user", "error", f"final stage runs as root (USER {user})")],
                )

    def test_last_user_in_final_stage_wins(self) -> None:
        text = f"FROM alpine:3.20@{DIGEST}\nUSER root\nRUN apk add curl\nUSER 1000:1000\n"
        self.assertEqual(audit(text), [])

    def test_user_in_earlier_stage_does_not_count(self) -> None:
        text = f"FROM alpine:3.20@{DIGEST} AS a\nUSER app\nFROM a\n"
        self.assertEqual(rules(audit(text)), ["root_user"])


class TestReporting(unittest.TestCase):
    def test_findings_are_ordered_and_carry_file_and_line(self) -> None:
        text = (
            "# syntax=docker/dockerfile:1\n"
            "FROM \\\n"
            "    python:3.9 AS build\n"
            "RUN pip wheel .\n"
            "from ubuntu\n"
            "USER root\n"
        )
        findings = audit_dockerfile("svc/Dockerfile", text)
        self.assertEqual(
            [(finding.line, finding.rule) for finding in findings],
            [
                (2, "eol_base_image"),
                (2, "missing_digest"),
                (5, "latest_tag"),
                (5, "missing_digest"),
                (6, "root_user"),
            ],
        )
        self.assertEqual({finding.file for finding in findings}, {"svc/Dockerfile"})

    def test_rules_cover_every_reported_rule(self) -> None:
        findings = audit("FROM node:14\nFROM debian\nUSER 0\n")
        self.assertTrue(set(rules(findings)) <= set(RULES))
        self.assertEqual(set(rules(findings)), set(RULES))

    def test_to_dict_and_determinism(self) -> None:
        text = "FROM ubuntu:20.04\nFROM python:3.8 AS x\n"
        first = audit(text)
        self.assertEqual(first, audit(text))
        self.assertEqual(
            first[0].to_dict(),
            {
                "file": "Dockerfile",
                "line": 1,
                "rule": "eol_base_image",
                "severity": "error",
                "message": "base image ubuntu:20.04 is end-of-life (ubuntu 20.04)",
            },
        )


if __name__ == "__main__":
    unittest.main()
