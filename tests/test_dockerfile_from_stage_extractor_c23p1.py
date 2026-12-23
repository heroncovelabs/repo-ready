from __future__ import annotations

import pytest

from repo_ready.dockerfile_from_stage_extractor_c23p1 import (
    DockerfileFromError,
    FromInstruction,
    parse_from_instructions,
)

DIGEST = "sha256:" + "a" * 64


def test_simple_image_without_tag_or_digest() -> None:
    result = parse_from_instructions("FROM python\n")
    assert result == [FromInstruction(1, "python", "python", None, None, None, None)]


def test_tag_is_split_from_repository() -> None:
    result = parse_from_instructions("FROM python:3.12-slim\n")
    assert result[0].repository == "python"
    assert result[0].tag == "3.12-slim"
    assert result[0].digest is None


def test_digest_only() -> None:
    result = parse_from_instructions(f"FROM alpine@{DIGEST}\n")
    assert result[0].repository == "alpine"
    assert result[0].tag is None
    assert result[0].digest == DIGEST


def test_tag_and_digest_together() -> None:
    result = parse_from_instructions(f"FROM node:20-alpine@{DIGEST}\n")
    assert result[0].repository == "node"
    assert result[0].tag == "20-alpine"
    assert result[0].digest == DIGEST
    assert result[0].reference == f"node:20-alpine@{DIGEST}"


def test_registry_with_port_is_not_mistaken_for_tag() -> None:
    result = parse_from_instructions("FROM registry.local:5000/team/app\n")
    assert result[0].repository == "registry.local:5000/team/app"
    assert result[0].tag is None


def test_registry_with_port_and_tag() -> None:
    result = parse_from_instructions("FROM registry.local:5000/app:1.2\n")
    assert result[0].repository == "registry.local:5000/app"
    assert result[0].tag == "1.2"


def test_named_stage_is_extracted() -> None:
    result = parse_from_instructions("FROM golang:1.22 AS builder\n")
    assert result[0].stage == "builder"
    assert result[0].tag == "1.22"


def test_as_keyword_is_case_insensitive() -> None:
    result = parse_from_instructions("from golang:1.22 as Builder\n")
    assert result[0].stage == "Builder"


def test_instruction_keyword_is_case_insensitive() -> None:
    result = parse_from_instructions("from python:3.12\n")
    assert len(result) == 1


def test_platform_flag_is_captured_and_not_part_of_reference() -> None:
    result = parse_from_instructions("FROM --platform=linux/amd64 golang:1.22 AS build\n")
    assert result[0].platform == "linux/amd64"
    assert result[0].reference == "golang:1.22"
    assert result[0].stage == "build"


def test_platform_variable_is_kept_raw() -> None:
    result = parse_from_instructions("FROM --platform=$BUILDPLATFORM python:3.12\n")
    assert result[0].platform == "$BUILDPLATFORM"


def test_multiple_stages_in_file_order() -> None:
    text = (
        "FROM golang:1.22 AS builder\n"
        "RUN go build\n"
        "FROM debian:12-slim\n"
        "COPY --from=builder /app /app\n"
        f"FROM gcr.io/distroless/base@{DIGEST} AS final\n"
    )
    result = parse_from_instructions(text)
    assert [item.stage for item in result] == ["builder", None, "final"]
    assert [item.line for item in result] == [1, 3, 5]
    assert result[2].repository == "gcr.io/distroless/base"
    assert result[2].digest == DIGEST


def test_comments_are_ignored() -> None:
    text = (
        "# FROM fake:1.0 AS ghost\n"
        "   # indented comment\n"
        "FROM python:3.12\n"
        "# FROM fake:2.0 AS ghost2\n"
    )
    result = parse_from_instructions(text)
    assert len(result) == 1
    assert result[0].line == 3
    assert result[0].repository == "python"


def test_trailing_hash_is_not_a_comment_and_is_rejected() -> None:
    with pytest.raises(DockerfileFromError, match="unexpected tokens"):
        parse_from_instructions("FROM python:3.12 # note\n")


def test_comment_lines_inside_continuation_are_skipped() -> None:
    text = (
        "FROM \\\n"
        "# a comment in the middle\n"
        "  --platform=linux/arm64 \\\n"
        "  python:3.12 \\\n"
        "  AS runtime\n"
    )
    result = parse_from_instructions(text)
    assert result == [
        FromInstruction(1, "python:3.12", "python", "3.12", None, "runtime", "linux/arm64")
    ]


def test_blank_lines_are_ignored() -> None:
    result = parse_from_instructions("\n\nFROM python\n\n\n")
    assert result[0].line == 3


def test_from_inside_run_or_other_instruction_is_not_matched() -> None:
    text = "RUN echo FROM python\nLABEL note=FROM\n"
    assert parse_from_instructions(text) == []


def test_empty_text_returns_empty_list() -> None:
    assert parse_from_instructions("") == []


def test_text_without_from_returns_empty_list() -> None:
    assert parse_from_instructions("# just a comment\nRUN true\n") == []


def test_crlf_line_endings() -> None:
    result = parse_from_instructions("FROM python:3.12 AS base\r\nRUN true\r\n")
    assert result[0].stage == "base"


def test_build_arg_default_with_colon_is_not_a_tag() -> None:
    result = parse_from_instructions("FROM ${IMAGE:-python}\n")
    assert result[0].repository == "${IMAGE:-python}"
    assert result[0].tag is None


def test_build_arg_default_with_colon_and_tag() -> None:
    result = parse_from_instructions("FROM ${IMAGE:-python}:3.12\n")
    assert result[0].repository == "${IMAGE:-python}"
    assert result[0].tag == "3.12"


def test_variable_in_tag() -> None:
    result = parse_from_instructions("FROM python:${PY_VERSION}\n")
    assert result[0].repository == "python"
    assert result[0].tag == "${PY_VERSION}"


def test_reference_to_previous_stage_is_reported_as_written() -> None:
    result = parse_from_instructions("FROM builder AS final\n")
    assert result[0].repository == "builder"
    assert result[0].stage == "final"


def test_stage_names_with_separators_are_allowed() -> None:
    result = parse_from_instructions("FROM python AS build-stage.v2_x\n")
    assert result[0].stage == "build-stage.v2_x"


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError, match="text must be str, not NoneType"):
        parse_from_instructions(None)  # type: ignore[arg-type]


def test_bytes_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_from_instructions(b"FROM python\n")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        "FROM\n",
        "FROM   \n",
        "FROM --platform=linux/amd64\n",
    ],
)
def test_missing_image_reference_raises(text: str) -> None:
    with pytest.raises(DockerfileFromError, match="line 1: FROM requires an image reference"):
        parse_from_instructions(text)


def test_missing_image_reference_reports_line_of_continuation_start() -> None:
    with pytest.raises(DockerfileFromError, match="line 2"):
        parse_from_instructions("RUN true\nFROM \\\n  --platform=linux/amd64\n")


def test_stage_keyword_without_name_raises() -> None:
    with pytest.raises(DockerfileFromError, match="unexpected tokens"):
        parse_from_instructions("FROM python AS\n")


def test_extra_tokens_raise() -> None:
    with pytest.raises(DockerfileFromError, match="unexpected tokens"):
        parse_from_instructions("FROM python builder extra\n")


def test_bare_stage_name_without_as_raises() -> None:
    with pytest.raises(DockerfileFromError, match="unexpected tokens"):
        parse_from_instructions("FROM python builder\n")


def test_invalid_stage_name_raises() -> None:
    with pytest.raises(DockerfileFromError, match="invalid stage name '1bad'"):
        parse_from_instructions("FROM python AS 1bad\n")


def test_stage_name_with_slash_raises() -> None:
    with pytest.raises(DockerfileFromError, match="invalid stage name"):
        parse_from_instructions("FROM python AS a/b\n")


def test_duplicate_stage_name_raises_with_both_lines() -> None:
    text = "FROM python AS base\nFROM node AS base\n"
    with pytest.raises(DockerfileFromError, match="line 2: duplicate stage name 'base'.*line 1"):
        parse_from_instructions(text)


def test_duplicate_stage_name_is_case_insensitive() -> None:
    text = "FROM python AS Base\nFROM node AS base\n"
    with pytest.raises(DockerfileFromError, match="duplicate stage name"):
        parse_from_instructions(text)


@pytest.mark.parametrize(
    "digest",
    [
        "sha256:xyz",
        "sha256:" + "g" * 64,
        "sha256:",
        "",
        "deadbeef",
    ],
)
def test_invalid_digest_raises(digest: str) -> None:
    with pytest.raises(DockerfileFromError, match="invalid digest"):
        parse_from_instructions(f"FROM python@{digest}\n")


def test_empty_tag_raises() -> None:
    with pytest.raises(DockerfileFromError, match="empty tag"):
        parse_from_instructions("FROM python:\n")


def test_empty_repository_raises() -> None:
    with pytest.raises(DockerfileFromError, match="empty image name"):
        parse_from_instructions(f"FROM @{DIGEST}\n")


def test_empty_repository_with_tag_raises() -> None:
    with pytest.raises(DockerfileFromError, match="empty image name"):
        parse_from_instructions("FROM :3.12\n")


def test_unsupported_flag_raises() -> None:
    with pytest.raises(DockerfileFromError, match="unsupported FROM flag '--foo=bar'"):
        parse_from_instructions("FROM --foo=bar python\n")


def test_platform_flag_without_value_raises() -> None:
    with pytest.raises(DockerfileFromError, match="unsupported FROM flag '--platform'"):
        parse_from_instructions("FROM --platform python\n")


def test_empty_platform_value_raises() -> None:
    with pytest.raises(DockerfileFromError, match="unsupported FROM flag '--platform='"):
        parse_from_instructions("FROM --platform= python\n")


def test_duplicate_platform_flag_raises() -> None:
    with pytest.raises(DockerfileFromError, match="duplicate --platform flag"):
        parse_from_instructions("FROM --platform=linux/amd64 --platform=linux/arm64 python\n")


def test_error_is_value_error_subclass() -> None:
    assert issubclass(DockerfileFromError, ValueError)


def test_result_is_deterministic() -> None:
    text = "FROM python:3.12 AS a\nFROM node:20 AS b\n"
    assert parse_from_instructions(text) == parse_from_instructions(text)


def test_instruction_is_frozen() -> None:
    item = parse_from_instructions("FROM python\n")[0]
    with pytest.raises(AttributeError):
        item.tag = "3.12"  # type: ignore[misc]
