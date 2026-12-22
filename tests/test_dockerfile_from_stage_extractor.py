"""Tests for :mod:`repo_ready.dockerfile_from_stage_extractor`."""

from __future__ import annotations

import pytest

from repo_ready.dockerfile_from_stage_extractor import (
    DEFAULT_ESCAPE,
    SCRATCH,
    STAGE_PREFIX,
    FromStage,
    extract_from_stages,
    parse_image_reference,
)


def test_constants() -> None:
    assert SCRATCH == "scratch"
    assert STAGE_PREFIX == "stage-"
    assert DEFAULT_ESCAPE == "\\"


def test_empty_dockerfile_has_no_stages() -> None:
    result = extract_from_stages("")
    assert result["stages"] == []
    assert result["images"] == []
    assert result["digests"] == []
    assert result["stage_names"] == []
    assert result["named_stages"] == []
    assert result["unresolved"] == []
    assert result["total"] == 0


def test_comment_only_dockerfile_has_no_stages() -> None:
    text = "# syntax=docker/dockerfile:1\n# FROM python:3.12\n   \n\t\n"
    result = extract_from_stages(text)
    assert result["total"] == 0
    assert result["stages"] == []


def test_dockerfile_without_from_has_no_stages() -> None:
    result = extract_from_stages("RUN echo hi\nCOPY . /app\n")
    assert result["total"] == 0


def test_single_from_with_tag() -> None:
    result = extract_from_stages("FROM python:3.12-slim\n")
    (stage,) = result["stages"]
    assert isinstance(stage, FromStage)
    assert stage.index == 0
    assert stage.line == 1
    assert stage.image == "python:3.12-slim"
    assert stage.repository == "python"
    assert stage.tag == "3.12-slim"
    assert stage.digest is None
    assert stage.name == "stage-1"
    assert stage.named is False
    assert stage.base_stage is None
    assert stage.platform is None
    assert result["images"] == ["python:3.12-slim"]
    assert result["digests"] == []
    assert result["stage_names"] == ["stage-1"]
    assert result["named_stages"] == []


def test_from_with_digest_and_tag() -> None:
    digest = "sha256:" + "a" * 64
    result = extract_from_stages(f"FROM python:3.12-slim@{digest}\n")
    (stage,) = result["stages"]
    assert stage.repository == "python"
    assert stage.tag == "3.12-slim"
    assert stage.digest == digest
    assert result["digests"] == [digest]


def test_from_with_digest_only() -> None:
    digest = "sha256:" + "b" * 64
    result = extract_from_stages(f"FROM alpine@{digest}\n")
    (stage,) = result["stages"]
    assert stage.repository == "alpine"
    assert stage.tag is None
    assert stage.digest == digest


def test_registry_port_is_not_a_tag() -> None:
    result = extract_from_stages("FROM localhost:5000/team/app\n")
    (stage,) = result["stages"]
    assert stage.repository == "localhost:5000/team/app"
    assert stage.tag is None
    assert stage.digest is None


def test_registry_port_with_tag() -> None:
    result = extract_from_stages("FROM localhost:5000/team/app:1.2.3\n")
    (stage,) = result["stages"]
    assert stage.repository == "localhost:5000/team/app"
    assert stage.tag == "1.2.3"


def test_scratch_is_not_an_image() -> None:
    result = extract_from_stages("FROM scratch\n")
    (stage,) = result["stages"]
    assert stage.image == "scratch"
    assert stage.base_stage is None
    assert result["images"] == []


def test_named_stages_and_inheritance() -> None:
    text = (
        "FROM python:3.12 AS Builder\n"
        "RUN pip install build\n"
        "FROM Builder AS Final\n"
        "COPY --from=builder /out /app\n"
    )
    result = extract_from_stages(text)
    builder, final = result["stages"]
    assert builder.name == "builder"
    assert builder.named is True
    assert builder.base_stage is None
    assert final.name == "final"
    assert final.named is True
    assert final.base_stage == "builder"
    assert result["images"] == ["python:3.12"]
    assert result["stage_names"] == ["builder", "final"]
    assert result["named_stages"] == ["builder", "final"]


def test_stage_reference_is_case_insensitive() -> None:
    result = extract_from_stages("FROM alpine AS Build\nFROM BUILD\n")
    assert result["stages"][1].base_stage == "build"
    assert result["images"] == ["alpine"]


def test_unnamed_stage_numbering_skips_nothing() -> None:
    text = "FROM alpine\nFROM alpine AS mid\nFROM alpine\n"
    result = extract_from_stages(text)
    assert result["stage_names"] == ["stage-1", "mid", "stage-3"]
    assert result["named_stages"] == ["mid"]
    assert [stage.index for stage in result["stages"]] == [0, 1, 2]


def test_platform_flag_is_extracted() -> None:
    text = "FROM --platform=linux/amd64 python:3.12 AS base\nFROM --platform=$BUILDPLATFORM alpine\n"
    result = extract_from_stages(text)
    first, second = result["stages"]
    assert first.platform == "linux/amd64"
    assert first.image == "python:3.12"
    assert first.name == "base"
    assert second.platform == "$BUILDPLATFORM"
    assert second.image == "alpine"


def test_keywords_are_case_insensitive() -> None:
    result = extract_from_stages("from alpine as Base\nFrom base as Final\n")
    assert result["stage_names"] == ["base", "final"]
    assert result["stages"][1].base_stage == "base"


def test_comments_are_ignored() -> None:
    text = (
        "# leading comment\n"
        "FROM alpine AS base\n"
        "  # indented comment\n"
        "RUN echo hi\n"
        "# FROM python:3.12\n"
        "FROM base\n"
    )
    result = extract_from_stages(text)
    assert result["total"] == 2
    assert result["images"] == ["alpine"]
    assert [stage.line for stage in result["stages"]] == [2, 6]


def test_continuation_is_folded() -> None:
    text = "FROM \\\n  python:3.12 \\\n  AS base\n"
    result = extract_from_stages(text)
    (stage,) = result["stages"]
    assert stage.line == 1
    assert stage.image == "python:3.12"
    assert stage.name == "base"


def test_comment_inside_continuation_is_ignored() -> None:
    text = "FROM \\\n# a comment\n  alpine AS base\n"
    result = extract_from_stages(text)
    (stage,) = result["stages"]
    assert stage.image == "alpine"
    assert stage.name == "base"


def test_escape_directive_changes_continuation_character() -> None:
    text = "# escape=`\nFROM `\n  alpine AS base\n"
    result = extract_from_stages(text)
    (stage,) = result["stages"]
    assert stage.image == "alpine"
    assert stage.name == "base"


def test_backslash_is_not_a_continuation_with_escape_directive() -> None:
    text = "# escape=`\nFROM alpine\\\n"
    result = extract_from_stages(text)
    (stage,) = result["stages"]
    assert stage.image == "alpine\\"


def test_global_arg_defaults_are_substituted() -> None:
    text = 'ARG BASE=python:3.12\nARG TAG="slim"\nFROM ${BASE}-${TAG} AS base\n'
    result = extract_from_stages(text)
    (stage,) = result["stages"]
    assert stage.image == "python:3.12-slim"
    assert result["unresolved"] == []


def test_unknown_variable_is_kept_and_reported() -> None:
    result = extract_from_stages("FROM $BASE:1.0 AS base\n")
    (stage,) = result["stages"]
    assert stage.image == "$BASE:1.0"
    assert result["unresolved"] == ["$BASE"]


def test_arg_inside_stage_is_not_global() -> None:
    text = "FROM alpine\nARG BASE=python:3.12\nFROM ${BASE}\n"
    result = extract_from_stages(text)
    assert result["stages"][1].image == "${BASE}"
    assert result["unresolved"] == ["${BASE}"]


def test_images_and_digests_are_sorted_and_distinct() -> None:
    digest_a = "sha256:" + "a" * 64
    digest_b = "sha256:" + "b" * 64
    text = (
        f"FROM python:3.12@{digest_b} AS one\n"
        f"FROM alpine@{digest_a} AS two\n"
        "FROM python:3.12 AS three\n"
        "FROM one AS four\n"
    )
    result = extract_from_stages(text)
    assert result["images"] == [f"alpine@{digest_a}", f"python:3.12", f"python:3.12@{digest_b}"]
    assert result["digests"] == [digest_a, digest_b]
    assert result["total"] == 4


def test_result_is_deterministic() -> None:
    text = "FROM alpine AS a\nFROM a AS b\nFROM python:3.12\n"
    assert extract_from_stages(text) == extract_from_stages(text)


def test_stage_to_dict_round_trip() -> None:
    (stage,) = extract_from_stages("FROM alpine:3.19 AS base\n")["stages"]
    assert stage.to_dict() == {
        "index": 0,
        "line": 1,
        "image": "alpine:3.19",
        "repository": "alpine",
        "tag": "3.19",
        "digest": None,
        "name": "base",
        "named": True,
        "base_stage": None,
        "platform": None,
    }


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        extract_from_stages(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        extract_from_stages(b"FROM alpine\n")  # type: ignore[arg-type]


def test_from_without_image_raises_value_error() -> None:
    with pytest.raises(ValueError):
        extract_from_stages("FROM\n")
    with pytest.raises(ValueError):
        extract_from_stages("FROM --platform=linux/amd64\n")


def test_malformed_reference_raises_value_error() -> None:
    with pytest.raises(ValueError):
        extract_from_stages("FROM alpine@\n")
    with pytest.raises(ValueError):
        extract_from_stages("FROM alpine@sha256:nothex\n")
    with pytest.raises(ValueError):
        extract_from_stages("FROM alpine:\n")


def test_parse_image_reference_happy_paths() -> None:
    assert parse_image_reference("python:3.12-slim") == ("python", "3.12-slim", None)
    assert parse_image_reference("python") == ("python", None, None)
    assert parse_image_reference("localhost:5000/app") == ("localhost:5000/app", None, None)
    assert parse_image_reference("ghcr.io/org/app:1@sha256:" + "c" * 64) == (
        "ghcr.io/org/app",
        "1",
        "sha256:" + "c" * 64,
    )


def test_parse_image_reference_errors() -> None:
    with pytest.raises(TypeError):
        parse_image_reference(1)  # type: ignore[arg-type]
    for bad in ("", "@sha256:" + "a" * 64, "alpine@", "alpine@sha256:xyz", "alpine:"):
        with pytest.raises(ValueError):
            parse_image_reference(bad)
