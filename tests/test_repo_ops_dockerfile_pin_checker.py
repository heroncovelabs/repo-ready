import unittest

from repo_ready.repo_ops_dockerfile_pin_checker import (
    ERROR,
    RULES,
    WARNING,
    PinFinding,
    check_dockerfile,
    check_dockerfiles,
    render_markdown,
)

DIGEST = "sha256:" + "a" * 64


def rules(text: str) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule, f.subject) for f in check_dockerfile(text)]


class TestBaseImages(unittest.TestCase):
    def test_pinned_images_have_no_findings(self) -> None:
        text = f"FROM python:3.12.4-slim\nFROM alpine@{DIGEST}\nFROM registry.local:5000/team/app:1.2@{DIGEST}\n"
        self.assertEqual(check_dockerfile(text), [])

    def test_untagged_and_latest_images_are_errors(self) -> None:
        text = "FROM ubuntu\nFROM node:LATEST\nFROM registry.local:5000/app\n"
        self.assertEqual(
            rules(text),
            [
                (1, "base_image_untagged", "ubuntu"),
                (2, "base_image_latest", "node:LATEST"),
                (3, "base_image_untagged", "registry.local:5000/app"),
            ],
        )
        self.assertTrue(all(f.severity == ERROR for f in check_dockerfile(text)))

    def test_malformed_digest_falls_back_to_the_tag(self) -> None:
        self.assertEqual(rules("FROM redis@sha256:abc\n"), [(1, "base_image_untagged", "redis@sha256:abc")])
        self.assertEqual(rules("FROM redis:7.2@sha256:abc\n"), [])

    def test_build_arguments_are_resolved_from_defaults(self) -> None:
        text = "ARG BASE=python\nARG TAG=3.12\nFROM ${BASE}:$TAG\nFROM $BASE\n"
        self.assertEqual(rules(text), [(4, "base_image_untagged", "python")])

    def test_arguments_after_first_from_are_not_global(self) -> None:
        text = "FROM python:3.12\nARG LATER=alpine\nFROM $LATER\n"
        self.assertEqual(rules(text), [(3, "base_image_unresolved", "$LATER")])
        self.assertEqual(check_dockerfile(text)[0].severity, WARNING)

    def test_scratch_stages_and_flags_are_skipped(self) -> None:
        text = "FROM --platform=linux/amd64 golang:1.22 AS build\nFROM build\nFROM scratch\nFROM --platform=$P debian\n"
        self.assertEqual(rules(text), [(4, "base_image_untagged", "debian")])

    def test_empty_from_is_ignored(self) -> None:
        self.assertEqual(check_dockerfile("FROM\n"), [])


class TestPipInstall(unittest.TestCase):
    def test_exact_pins_pass(self) -> None:
        text = "FROM python:3.12\nRUN pip install --no-cache-dir requests==2.31.0 'uvicorn[standard]==0.30.1' x===1.0\n"
        self.assertEqual(check_dockerfile(text), [])

    def test_unpinned_and_loose_packages(self) -> None:
        text = "\n".join(
            [
                "FROM python:3.12",
                "RUN pip install flask 'django>=4.2' 'attrs~=23.1' 'pytz==2024.*' 'idna>=3,<4' 'rich[jupyter]'",
            ]
        )
        self.assertEqual(
            rules(text),
            [
                (2, "pip_unpinned", "flask"),
                (2, "pip_unpinned", "rich[jupyter]"),
                (2, "pip_loose_version", "attrs~=23.1"),
                (2, "pip_loose_version", "django>=4.2"),
                (2, "pip_loose_version", "idna>=3,<4"),
                (2, "pip_loose_version", "pytz==2024.*"),
            ],
        )

    def test_pip_variants_are_detected(self) -> None:
        text = "\n".join(
            [
                "FROM python:3.12",
                "RUN pip3 install a",
                "RUN python -m pip install b",
                "RUN /usr/local/bin/pip3.12 install c",
                "RUN sudo python3 -m pip --quiet install d",
                'RUN ["pip", "install", "e"]',
            ]
        )
        self.assertEqual(
            [(line, subject) for line, _, subject in rules(text)],
            [(2, "a"), (3, "b"), (4, "c"), (5, "d"), (6, "e")],
        )

    def test_chained_commands_and_continuations(self) -> None:
        text = "FROM python:3.12\nRUN apt-get update && \\\n    pip install --upgrade pip; pip install six==1.16.0 || pip install wheel\n"
        self.assertEqual(rules(text), [(2, "pip_unpinned", "pip"), (2, "pip_unpinned", "wheel")])

    def test_non_specifier_arguments_are_skipped(self) -> None:
        text = "\n".join(
            [
                "FROM python:3.12",
                "RUN pip install -r requirements.txt -c constraints.txt -e . --index-url https://pypi.example/simple",
                "RUN pip install ./pkg dist/app-1.0-py3-none-any.whl git+https://example.com/repo.git $EXTRA",
                "RUN pip install --target=/opt/lib --no-deps 'pkg==1.0; python_version < \"3.13\"'",
                "RUN pip download flask && pip --version && pip",
            ]
        )
        self.assertEqual(check_dockerfile(text), [])

    def test_redirections_are_not_packages(self) -> None:
        text = "FROM python:3.12\nRUN pip install numpy==1.26.4 2>&1 > /tmp/log\n"
        self.assertEqual(check_dockerfile(text), [])

    def test_unquoted_range_is_a_shell_redirection(self) -> None:
        self.assertEqual(rules("FROM python:3.12\nRUN pip install pkg>=1.0\n"), [(2, "pip_unpinned", "pkg")])

    def test_unbalanced_quotes_are_reported(self) -> None:
        self.assertEqual(
            rules("FROM python:3.12\nRUN pip install 'flask\n"),
            [(2, "run_unparseable", "pip install 'flask")],
        )

    def test_invalid_exec_form_falls_back_to_shell_form(self) -> None:
        self.assertEqual(rules('FROM python:3.12\nRUN [1, "pip install x"]\n'), [])


class TestInvalidInput(unittest.TestCase):
    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            check_dockerfile(None)  # type: ignore[arg-type]

    def test_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            check_dockerfile("FROM ubuntu", 3)  # type: ignore[arg-type]

    def test_blank_path(self) -> None:
        with self.assertRaises(ValueError):
            check_dockerfile("FROM ubuntu", "  ")

    def test_non_mapping_files(self) -> None:
        with self.assertRaises(TypeError):
            check_dockerfiles(["Dockerfile"])  # type: ignore[arg-type]

    def test_empty_text(self) -> None:
        self.assertEqual(check_dockerfile(""), [])
        self.assertEqual(check_dockerfile("# only a comment\n\n"), [])


class TestMultipleFilesAndReport(unittest.TestCase):
    FILES = {
        "services/b/Dockerfile": "FROM node\n",
        "Dockerfile": "FROM python:3.12\nRUN pip install flask\n",
    }

    def test_findings_are_sorted_and_deterministic(self) -> None:
        first = check_dockerfiles(self.FILES)
        second = check_dockerfiles(dict(reversed(list(self.FILES.items()))))
        self.assertEqual(first, second)
        self.assertEqual([(f.path, f.rule) for f in first], [("Dockerfile", "pip_unpinned"), ("services/b/Dockerfile", "base_image_untagged")])

    def test_to_dict(self) -> None:
        finding = check_dockerfile("FROM node\n", "public repo/Dockerfile")[0]
        self.assertIsInstance(finding, PinFinding)
        self.assertEqual(
            finding.to_dict(),
            {
                "path": "public repo/Dockerfile",
                "line": 1,
                "rule": "base_image_untagged",
                "severity": ERROR,
                "subject": "node",
                "message": "base image node has no tag and floats on latest",
            },
        )

    def test_rules_have_unique_identifiers(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))

    def test_markdown_report(self) -> None:
        report = render_markdown(check_dockerfiles(self.FILES))
        self.assertIn("2 finding(s): 2 error(s), 0 warning(s).", report)
        self.assertIn("| Dockerfile | 2 | pip_unpinned | error | pip package flask has no version pin |", report)
        self.assertTrue(report.endswith("The Ormas team\n"))

    def test_markdown_report_without_findings(self) -> None:
        report = render_markdown(check_dockerfiles({"private repo/Dockerfile": "FROM python:3.12\n"}))
        self.assertIn("All base images and pip packages are pinned.", report)
        self.assertEqual(report, render_markdown([]))


if __name__ == "__main__":
    unittest.main()
