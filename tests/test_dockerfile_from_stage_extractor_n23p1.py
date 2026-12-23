import unittest

from repo_ready.dockerfile_from_stage_extractor_n23p1 import parse_from_stages

DIGEST = "sha256:" + "a" * 64


def stage(**overrides: object) -> dict:
    base = {"index": 0, "image": "alpine", "tag": None, "digest": None, "stage": None, "platform": None, "line": 1}
    base.update(overrides)
    return base


class TestHappyPaths(unittest.TestCase):
    def test_simple_image(self) -> None:
        self.assertEqual(parse_from_stages("FROM alpine\n"), [stage()])

    def test_tag(self) -> None:
        self.assertEqual(parse_from_stages("FROM python:3.12-slim\n"), [stage(image="python", tag="3.12-slim")])

    def test_digest_only(self) -> None:
        self.assertEqual(
            parse_from_stages(f"FROM alpine@{DIGEST}\n"),
            [stage(image="alpine", digest=DIGEST)],
        )

    def test_tag_and_digest(self) -> None:
        self.assertEqual(
            parse_from_stages(f"FROM node:20@{DIGEST}\n"),
            [stage(image="node", tag="20", digest=DIGEST)],
        )

    def test_named_stage_keeps_case(self) -> None:
        self.assertEqual(parse_from_stages("FROM golang:1.22 AS Builder\n"), [stage(image="golang", tag="1.22", stage="Builder")])

    def test_lowercase_as_keyword(self) -> None:
        self.assertEqual(parse_from_stages("FROM golang:1.22 as build\n"), [stage(image="golang", tag="1.22", stage="build")])

    def test_registry_with_port_and_path(self) -> None:
        self.assertEqual(
            parse_from_stages("FROM localhost:5000/team/app:1.2\n"),
            [stage(image="localhost:5000/team/app", tag="1.2")],
        )
        self.assertEqual(parse_from_stages("FROM localhost:5000/app\n"), [stage(image="localhost:5000/app")])

    def test_platform_flag(self) -> None:
        self.assertEqual(
            parse_from_stages("FROM --platform=linux/amd64 golang:1.22 AS build\n"),
            [stage(image="golang", tag="1.22", stage="build", platform="linux/amd64")],
        )

    def test_multiple_stages_in_order_with_indexes(self) -> None:
        text = "FROM golang:1.22 AS build\nRUN go build\nFROM scratch\nCOPY --from=build /app /app\n"
        self.assertEqual(
            parse_from_stages(text),
            [
                stage(index=0, image="golang", tag="1.22", stage="build", line=1),
                stage(index=1, image="scratch", line=3),
            ],
        )

    def test_no_from_returns_empty_list(self) -> None:
        self.assertEqual(parse_from_stages("RUN echo hi\nCOPY . /app\n"), [])

    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(parse_from_stages(""), [])

    def test_build_argument_reference_is_kept_verbatim(self) -> None:
        self.assertEqual(parse_from_stages("FROM ${BASE}\n"), [stage(image="${BASE}")])
        self.assertEqual(parse_from_stages("FROM python:${PY_TAG}\n"), [stage(image="python", tag="${PY_TAG}")])


class TestCommentsAndLayout(unittest.TestCase):
    def test_comments_are_ignored(self) -> None:
        text = "# FROM evil:1 AS fake\n# comment\nFROM alpine:3.19 AS base\n"
        self.assertEqual(parse_from_stages(text), [stage(image="alpine", tag="3.19", stage="base", line=3)])

    def test_indented_comment_is_ignored(self) -> None:
        self.assertEqual(parse_from_stages("   # FROM x\nFROM y:1\n"), [stage(image="y", tag="1", line=2)])

    def test_continuation_across_lines(self) -> None:
        text = "FROM \\\n  --platform=linux/arm64 \\\n  alpine:3 \\\n  AS base\n"
        self.assertEqual(
            parse_from_stages(text),
            [stage(image="alpine", tag="3", stage="base", platform="linux/arm64", line=1)],
        )

    def test_comment_inside_continuation_is_ignored(self) -> None:
        self.assertEqual(parse_from_stages("FROM alpine \\\n# note\n  AS base\n"), [stage(image="alpine", stage="base")])

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(
            parse_from_stages("FROM alpine:3\r\nFROM debian\r\n"),
            [stage(index=0, image="alpine", tag="3"), stage(index=1, image="debian", line=2)],
        )

    def test_deterministic(self) -> None:
        text = f"FROM a:1 AS x\nFROM b@{DIGEST}\n"
        self.assertEqual(parse_from_stages(text), parse_from_stages(text))


class TestErrors(unittest.TestCase):
    def assertRaisesMessage(self, text: str, fragment: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_from_stages(text)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_from_stages(None)  # type: ignore[arg-type]

    def test_from_without_image(self) -> None:
        self.assertRaisesMessage("FROM\n", "line 1: FROM requires a base image")
        self.assertRaisesMessage("RUN x\nFROM --platform=linux/amd64\n", "line 2")

    def test_unsupported_flag(self) -> None:
        self.assertRaisesMessage("FROM --chown=a:b alpine\n", "unsupported FROM flag '--chown=a:b'")

    def test_empty_platform_value(self) -> None:
        self.assertRaisesMessage("FROM --platform= alpine\n", "unsupported FROM flag")

    def test_flag_without_value(self) -> None:
        self.assertRaisesMessage("FROM --platform alpine\n", "unsupported FROM flag")

    def test_too_many_tokens(self) -> None:
        self.assertRaisesMessage("FROM alpine debian\n", "malformed FROM instruction")
        self.assertRaisesMessage("FROM alpine AS a b\n", "malformed FROM instruction")

    def test_as_without_name(self) -> None:
        self.assertRaisesMessage("FROM alpine AS\n", "malformed FROM instruction")

    def test_invalid_stage_name(self) -> None:
        self.assertRaisesMessage("FROM alpine AS 1build\n", "invalid stage name '1build'")
        self.assertRaisesMessage("FROM alpine AS my_build!\n", "invalid stage name")

    def test_duplicate_stage_name_case_insensitive(self) -> None:
        self.assertRaisesMessage("FROM a AS build\nFROM b AS BUILD\n", "line 2: duplicate stage name 'BUILD'")

    def test_empty_tag(self) -> None:
        self.assertRaisesMessage("FROM alpine:\n", "empty tag")

    def test_invalid_tag(self) -> None:
        self.assertRaisesMessage("FROM alpine:-bad\n", "invalid tag '-bad'")

    def test_invalid_digest(self) -> None:
        self.assertRaisesMessage("FROM alpine@\n", "invalid digest ''")
        self.assertRaisesMessage("FROM alpine@sha256\n", "invalid digest 'sha256'")
        self.assertRaisesMessage("FROM alpine@sha256:xyz\n", "invalid digest 'sha256:xyz'")

    def test_empty_image_name(self) -> None:
        self.assertRaisesMessage("FROM :1.0\n", "empty image name")
        self.assertRaisesMessage("FROM @" + DIGEST + "\n", "empty image name")


if __name__ == "__main__":
    unittest.main()
