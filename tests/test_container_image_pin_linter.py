import unittest

from repo_ready.container_image_pin_linter import RULES, ContainerPinFinding, lintContainerImagePins

DIGEST = "sha256:" + "a" * 64


def rules(files: dict) -> list[tuple[str, int, str, str]]:
    return [(f.file, f.line, f.image, f.rule) for f in lintContainerImagePins(files)]


class TestDockerfile(unittest.TestCase):
    def test_digest_pinned_images_have_no_findings(self) -> None:
        text = f"FROM python:3.12.4-slim@{DIGEST}\nFROM alpine@{DIGEST}\n"
        self.assertEqual(lintContainerImagePins({"Dockerfile": text}), [])

    def test_each_rule_is_reported(self) -> None:
        text = "\n".join(
            [
                "FROM ubuntu",
                "FROM node:latest",
                "FROM python:3-slim",
                "FROM debian:bookworm",
                "FROM nginx:stable",
                "FROM python:3.12.4-slim",
                "FROM redis:7.2@sha256:abc",
            ]
        )
        self.assertEqual(
            rules({"Dockerfile": text}),
            [
                ("Dockerfile", 1, "ubuntu", "missing_tag"),
                ("Dockerfile", 2, "node:latest", "latest_tag"),
                ("Dockerfile", 3, "python:3-slim", "floating_tag"),
                ("Dockerfile", 4, "debian:bookworm", "floating_tag"),
                ("Dockerfile", 5, "nginx:stable", "floating_tag"),
                ("Dockerfile", 6, "python:3.12.4-slim", "missing_digest"),
                ("Dockerfile", 7, "redis:7.2@sha256:abc", "invalid_digest"),
            ],
        )

    def test_finding_fields_and_severity(self) -> None:
        [finding] = lintContainerImagePins({"Dockerfile": "FROM node:latest\n"})
        self.assertEqual(
            finding,
            ContainerPinFinding(
                "Dockerfile", 1, "node:latest", "latest_tag", "error", "image node:latest floats on the latest tag"
            ),
        )
        self.assertEqual(finding.to_dict()["severity"], "error")
        [finding] = lintContainerImagePins({"Dockerfile": "FROM node:20.11.1\n"})
        self.assertEqual(finding.severity, "warning")

    def test_registry_port_is_not_a_tag(self) -> None:
        self.assertEqual(
            rules({"Dockerfile": "FROM localhost:5000/team/app\nFROM localhost:5000/team/app:1.4.2\n"}),
            [
                ("Dockerfile", 1, "localhost:5000/team/app", "missing_tag"),
                ("Dockerfile", 2, "localhost:5000/team/app:1.4.2", "missing_digest"),
            ],
        )

    def test_scratch_and_stage_references_are_skipped(self) -> None:
        text = f"FROM golang:1.22.3@{DIGEST} AS build\nFROM build AS test\nFROM scratch\nCOPY --from=build /app /app\n"
        self.assertEqual(lintContainerImagePins({"Dockerfile": text}), [])

    def test_platform_flag_is_ignored(self) -> None:
        self.assertEqual(
            rules({"Dockerfile": "FROM --platform=linux/amd64 node:20\n"}),
            [("Dockerfile", 1, "node:20", "floating_tag")],
        )

    def test_arg_defaults_are_resolved_and_unresolved_are_skipped(self) -> None:
        text = "ARG BASE=python\nARG TAG=latest\nFROM ${BASE}:$TAG\nFROM $OTHER\n"
        self.assertEqual(rules({"Dockerfile": text}), [("Dockerfile", 3, "python:latest", "latest_tag")])

    def test_dockerfile_name_variants(self) -> None:
        files = {name: "FROM ubuntu\n" for name in ("Dockerfile.dev", "build/api.dockerfile", "Containerfile")}
        self.assertEqual(
            [f.file for f in lintContainerImagePins(files)],
            ["Containerfile", "Dockerfile.dev", "build/api.dockerfile"],
        )


class TestCompose(unittest.TestCase):
    def test_compose_images(self) -> None:
        text = "\n".join(
            [
                "services:",
                "  db:",
                '    image: "postgres:16"  # database',
                "  cache:",
                "    image: 'redis'",
                "  web:",
                f"    image: nginx:1.27.0@{DIGEST}",
                "  app:",
                "    image: ${REGISTRY}/app:1.0.0",
                "    build: .",
            ]
        )
        self.assertEqual(
            rules({"docker-compose.yml": text}),
            [
                ("docker-compose.yml", 3, "postgres:16", "floating_tag"),
                ("docker-compose.yml", 5, "redis", "missing_tag"),
            ],
        )

    def test_compose_file_names(self) -> None:
        files = {
            name: "services:\n  a:\n    image: busybox:latest\n"
            for name in ("compose.yaml", "deploy/docker-compose.prod.yml", "values.yml")
        }
        self.assertEqual(
            [f.file for f in lintContainerImagePins(files)],
            ["compose.yaml", "deploy/docker-compose.prod.yml"],
        )

    def test_container_key_is_not_scanned_in_compose(self) -> None:
        self.assertEqual(lintContainerImagePins({"compose.yml": "x:\n  container: ubuntu\n"}), [])


class TestWorkflow(unittest.TestCase):
    def test_workflow_containers_services_and_docker_steps(self) -> None:
        text = "\n".join(
            [
                "jobs:",
                "  test:",
                "    runs-on: ubuntu-latest",
                "    container: node:20",
                "    services:",
                "      db:",
                "        image: postgres",
                "  build:",
                "    container:",
                "      image: ${{ matrix.image }}",
                "    steps:",
                "      - uses: actions/checkout@v4",
                "      - uses: docker://alpine:3.19.1",
                f"      - uses: docker://alpine@{DIGEST}",
                "      - image: rust:1-slim",
            ]
        )
        path = ".github/workflows/ci.yml"
        self.assertEqual(
            rules({path: text}),
            [
                (path, 4, "node:20", "floating_tag"),
                (path, 7, "postgres", "missing_tag"),
                (path, 13, "alpine:3.19.1", "missing_digest"),
                (path, 15, "rust:1-slim", "floating_tag"),
            ],
        )

    def test_yaml_outside_workflows_dir_is_ignored(self) -> None:
        self.assertEqual(lintContainerImagePins({"ci/ci.yml": "container: node:20\n"}), [])


class TestGeneral(unittest.TestCase):
    def test_empty_and_unknown_files(self) -> None:
        self.assertEqual(lintContainerImagePins({}), [])
        self.assertEqual(lintContainerImagePins({"Dockerfile": ""}), [])
        self.assertEqual(lintContainerImagePins({"README.md": "FROM ubuntu\nimage: ubuntu\n"}), [])

    def test_paths_are_normalised(self) -> None:
        files = {".\\svc\\Dockerfile": "FROM ubuntu\n", "./.github/workflows/a.yaml": "container: ubuntu\n"}
        findings = lintContainerImagePins(files)
        self.assertEqual([f.file for f in findings], [".github/workflows/a.yaml", "svc/Dockerfile"])

    def test_findings_are_sorted_and_deterministic(self) -> None:
        files = {"b/Dockerfile": "FROM b\nFROM a:latest\n", "a/Dockerfile": "FROM c:1\n"}
        reversed_files = dict(reversed(list(files.items())))
        first = lintContainerImagePins(files)
        self.assertEqual(first, lintContainerImagePins(reversed_files))
        self.assertEqual([(f.file, f.line) for f in first], [("a/Dockerfile", 1), ("b/Dockerfile", 1), ("b/Dockerfile", 2)])

    def test_rules_constant(self) -> None:
        self.assertEqual(RULES, ("invalid_digest", "missing_tag", "latest_tag", "floating_tag", "missing_digest"))

    def test_invalid_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            lintContainerImagePins(["Dockerfile"])
        with self.assertRaises(TypeError):
            lintContainerImagePins({"Dockerfile": b"FROM ubuntu"})


if __name__ == "__main__":
    unittest.main()
