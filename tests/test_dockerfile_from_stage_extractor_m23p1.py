import unittest

from repo_ready.dockerfile_from_stage_extractor_m23p1 import (
    FromStage,
    ImageReference,
    extract_from_stages,
    parse_image_reference,
)

DIGEST = "sha256:" + "ab12" * 16


class TestParseImageReference(unittest.TestCase):
    def test_name_only(self) -> None:
        self.assertEqual(parse_image_reference("alpine"), ImageReference("alpine", None, None))

    def test_name_and_tag(self) -> None:
        self.assertEqual(
            parse_image_reference("python:3.12-slim"),
            ImageReference("python", "3.12-slim", None),
        )

    def test_digest_only(self) -> None:
        self.assertEqual(
            parse_image_reference(f"alpine@{DIGEST}"),
            ImageReference("alpine", None, DIGEST),
        )

    def test_tag_and_digest(self) -> None:
        self.assertEqual(
            parse_image_reference(f"library/node:20@{DIGEST}"),
            ImageReference("library/node", "20", DIGEST),
        )

    def test_registry_port_is_not_a_tag(self) -> None:
        self.assertEqual(
            parse_image_reference("registry.local:5000/team/app"),
            ImageReference("registry.local:5000/team/app", None, None),
        )
        self.assertEqual(
            parse_image_reference("registry.local:5000/team/app:1.0"),
            ImageReference("registry.local:5000/team/app", "1.0", None),
        )

    def test_variable_tag_is_kept_verbatim(self) -> None:
        self.assertEqual(
            parse_image_reference("python:${PY_VERSION}"),
            ImageReference("python", "${PY_VERSION}", None),
        )

    def test_other_digest_algorithm(self) -> None:
        digest = "sha512:" + "0f" * 64
        self.assertEqual(parse_image_reference(f"app@{digest}").digest, digest)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_image_reference(None)  # type: ignore[arg-type]

    def test_invalid_references_raise_value_error(self) -> None:
        bad = [
            "",
            " alpine",
            "alp ine",
            "alpine:",
            ":latest",
            f"@{DIGEST}",
            "alpine@sha256:" + "a" * 63,
            "alpine@sha256:" + "A" * 64,
            "alpine@md5",
            "alpine@",
        ]
        for reference in bad:
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                parse_image_reference(reference)


class TestExtractFromStages(unittest.TestCase):
    def test_multistage_dockerfile(self) -> None:
        text = (
            "# syntax=docker/dockerfile:1\n"
            "ARG BASE=python:3.12\n"
            "FROM --platform=$BUILDPLATFORM golang:1.22 AS Builder\n"
            "RUN go build ./...\n"
            "\n"
            f"FROM gcr.io/distroless/static@{DIGEST} as runtime\n"
            "COPY --from=builder /out /app\n"
            "FROM builder AS test\n"
            "FROM scratch\n"
        )
        self.assertEqual(
            extract_from_stages(text),
            [
                FromStage(0, 3, ImageReference("golang", "1.22", None), "builder", "$BUILDPLATFORM", None),
                FromStage(1, 6, ImageReference("gcr.io/distroless/static", None, DIGEST), "runtime", None, None),
                FromStage(2, 8, ImageReference("builder", None, None), "test", None, "builder"),
                FromStage(3, 9, ImageReference("scratch", None, None), None, None, None),
            ],
        )

    def test_comments_are_ignored(self) -> None:
        text = "# FROM ubuntu AS commented\n    # FROM debian\nFROM alpine:3.19\n"
        stages = extract_from_stages(text)
        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0].image, ImageReference("alpine", "3.19", None))
        self.assertEqual(stages[0].line, 3)

    def test_line_continuation_with_interleaved_comment(self) -> None:
        text = "FROM \\\n  # a comment inside the continuation\n  node:20 \\\n  AS web\nRUN true\n"
        self.assertEqual(
            extract_from_stages(text),
            [FromStage(0, 1, ImageReference("node", "20", None), "web", None, None)],
        )

    def test_trailing_continuation_at_end_of_file(self) -> None:
        stages = extract_from_stages("FROM alpine \\")
        self.assertEqual(stages[0].image.name, "alpine")

    def test_keywords_are_case_insensitive(self) -> None:
        stages = extract_from_stages("from ubuntu:22.04 As Base\nFrom BASE\n")
        self.assertEqual(stages[0].stage_name, "base")
        self.assertEqual(stages[1].base_stage, "base")

    def test_stage_reference_requires_earlier_definition(self) -> None:
        stages = extract_from_stages("FROM later\nFROM alpine AS later\n")
        self.assertIsNone(stages[0].base_stage)

    def test_crlf_and_empty_input(self) -> None:
        self.assertEqual(extract_from_stages(""), [])
        self.assertEqual(extract_from_stages("# only a comment\n\n"), [])
        stages = extract_from_stages("RUN echo hi\r\nFROM alpine\r\n")
        self.assertEqual(stages[0].line, 2)

    def test_output_is_deterministic(self) -> None:
        text = "FROM a AS one\nFROM one AS two\nFROM b:1\n"
        self.assertEqual(extract_from_stages(text), extract_from_stages(text))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            extract_from_stages(b"FROM alpine")  # type: ignore[arg-type]

    def test_malformed_from_raises_value_error(self) -> None:
        bad = {
            "FROM": "requires an image",
            "FROM --platform=linux/amd64": "requires an image",
            "FROM alpine AS": "unexpected FROM arguments",
            "FROM alpine builder": "unexpected FROM arguments",
            "FROM alpine AS a b": "unexpected FROM arguments",
            "FROM alpine # trailing comment": "unexpected FROM arguments",
            "FROM alpine AS 1stage": "invalid stage name",
            "FROM alpine AS a AS b": "unexpected FROM arguments",
            "FROM --platform= alpine": "unsupported or malformed FROM flag",
            "FROM --chown=1 alpine": "unsupported or malformed FROM flag",
            "FROM --platform=a --platform=b alpine": "duplicate --platform flag",
            "FROM alpine@sha256:abc": "invalid digest",
        }
        for text, message in bad.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    extract_from_stages(text)

    def test_duplicate_stage_name_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, r"line 3: duplicate stage name 'Build'"):
            extract_from_stages("FROM alpine AS build\nRUN true\nFROM debian AS Build\n")


if __name__ == "__main__":
    unittest.main()
