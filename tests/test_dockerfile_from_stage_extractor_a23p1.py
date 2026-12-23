import unittest

from repo_ready.dockerfile_from_stage_extractor_a23p1 import extract_from_stages

DIGEST = "sha256:0123456789abcdef"


class TestHappyPaths(unittest.TestCase):
    def test_simple_image_with_tag(self) -> None:
        self.assertEqual(
            extract_from_stages("FROM python:3.12-slim\n"),
            [
                {
                    "index": 0,
                    "line": 1,
                    "image": "python:3.12-slim",
                    "tag": "3.12-slim",
                    "digest": None,
                    "stage": None,
                    "refers_to_stage": None,
                }
            ],
        )

    def test_image_with_digest_and_no_tag(self) -> None:
        [stage] = extract_from_stages(f"FROM alpine@{DIGEST}\n")
        self.assertIsNone(stage["tag"])
        self.assertEqual(stage["digest"], DIGEST)

    def test_tag_and_digest_together(self) -> None:
        [stage] = extract_from_stages(f"from node:20@{DIGEST}\n")
        self.assertEqual(stage["image"], f"node:20@{DIGEST}")
        self.assertEqual(stage["tag"], "20")
        self.assertEqual(stage["digest"], DIGEST)

    def test_named_stage(self) -> None:
        [stage] = extract_from_stages("FROM golang:1.22 AS builder\n")
        self.assertEqual(stage["stage"], "builder")

    def test_as_keyword_is_case_insensitive(self) -> None:
        [stage] = extract_from_stages("FROM golang:1.22 as Builder\n")
        self.assertEqual(stage["stage"], "Builder")

    def test_platform_flag_is_removed(self) -> None:
        [stage] = extract_from_stages("FROM --platform=linux/amd64 golang:1.22 AS build\n")
        self.assertEqual(stage["image"], "golang:1.22")
        self.assertEqual(stage["stage"], "build")

    def test_registry_port_is_not_a_tag(self) -> None:
        [stage] = extract_from_stages("FROM localhost:5000/team/app\n")
        self.assertIsNone(stage["tag"])
        self.assertEqual(stage["image"], "localhost:5000/team/app")

    def test_registry_port_with_tag(self) -> None:
        [stage] = extract_from_stages("FROM localhost:5000/team/app:1.2\n")
        self.assertEqual(stage["tag"], "1.2")

    def test_scratch_has_no_tag_or_digest(self) -> None:
        [stage] = extract_from_stages("FROM scratch\n")
        self.assertEqual(
            (stage["tag"], stage["digest"], stage["refers_to_stage"]), (None, None, None)
        )

    def test_multiple_stages_in_order(self) -> None:
        text = "FROM a:1 AS base\nRUN true\n\nFROM base AS app\nFROM b:2\n"
        stages = extract_from_stages(text)
        self.assertEqual([s["index"] for s in stages], [0, 1, 2])
        self.assertEqual([s["line"] for s in stages], [1, 4, 5])
        self.assertEqual([s["stage"] for s in stages], ["base", "app", None])

    def test_reference_to_earlier_stage(self) -> None:
        stages = extract_from_stages("FROM a:1 AS Base\nFROM base\nFROM c:3\n")
        self.assertEqual(stages[1]["refers_to_stage"], 0)
        self.assertIsNone(stages[2]["refers_to_stage"])

    def test_stage_name_does_not_refer_to_itself(self) -> None:
        [stage] = extract_from_stages("FROM base AS base\n")
        self.assertIsNone(stage["refers_to_stage"])

    def test_stage_reference_only_applies_to_earlier_stages(self) -> None:
        stages = extract_from_stages("FROM later\nFROM other AS later\n")
        self.assertIsNone(stages[0]["refers_to_stage"])


class TestCommentsAndLayout(unittest.TestCase):
    def test_comment_lines_are_ignored(self) -> None:
        text = "# FROM fake:1 AS ghost\n   # FROM also:fake\nFROM real:1\n"
        stages = extract_from_stages(text)
        self.assertEqual([s["image"] for s in stages], ["real:1"])
        self.assertEqual(stages[0]["line"], 3)

    def test_comment_inside_continuation_is_ignored(self) -> None:
        text = "FROM \\\n    # note\n    alpine:3 \\\n    AS base\n"
        [stage] = extract_from_stages(text)
        self.assertEqual(stage["image"], "alpine:3")
        self.assertEqual(stage["stage"], "base")
        self.assertEqual(stage["line"], 1)

    def test_continuation_joins_platform_on_next_line(self) -> None:
        [stage] = extract_from_stages("FROM \\\n  --platform=linux/arm64 \\\n  alpine:3.19\n")
        self.assertEqual(stage["image"], "alpine:3.19")

    def test_crlf_line_endings(self) -> None:
        stages = extract_from_stages("FROM a:1 AS x\r\nFROM x\r\n")
        self.assertEqual([s["stage"] for s in stages], ["x", None])
        self.assertEqual(stages[1]["refers_to_stage"], 0)

    def test_run_mentioning_from_is_not_a_stage(self) -> None:
        self.assertEqual(extract_from_stages("RUN echo FROM alpine\n"), [])

    def test_empty_text_has_no_stages(self) -> None:
        self.assertEqual(extract_from_stages(""), [])

    def test_only_comments_has_no_stages(self) -> None:
        self.assertEqual(extract_from_stages("# FROM a\n\n# b\n"), [])

    def test_deterministic(self) -> None:
        text = "FROM a:1 AS b\nFROM b\n"
        self.assertEqual(extract_from_stages(text), extract_from_stages(text))


class TestErrors(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for value in (None, b"FROM a", 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    extract_from_stages(value)  # type: ignore[arg-type]

    def test_missing_image(self) -> None:
        for text in ("FROM\n", "FROM --platform=linux/amd64\n"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "line 1: FROM has no image"):
                    extract_from_stages(text)

    def test_malformed_as_clause(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: malformed FROM clause"):
            extract_from_stages("FROM a\nFROM b AS\n")
        with self.assertRaisesRegex(ValueError, "malformed FROM clause"):
            extract_from_stages("FROM a extra words here\n")
        with self.assertRaisesRegex(ValueError, "malformed FROM clause"):
            extract_from_stages("FROM a TO b\n")

    def test_invalid_stage_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid stage name"):
            extract_from_stages("FROM a AS bad/name\n")
        with self.assertRaisesRegex(ValueError, "invalid stage name"):
            extract_from_stages("FROM a AS -lead\n")

    def test_duplicate_stage_name_is_case_insensitive(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2: duplicate stage name Build"):
            extract_from_stages("FROM a AS build\nFROM b AS Build\n")

    def test_empty_tag(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty tag"):
            extract_from_stages("FROM alpine:\n")

    def test_empty_name_before_digest(self) -> None:
        with self.assertRaisesRegex(ValueError, "image is empty"):
            extract_from_stages(f"FROM @{DIGEST}\n")

    def test_empty_digest(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty digest"):
            extract_from_stages("FROM alpine@\n")

    def test_malformed_digest(self) -> None:
        for digest in ("abc", "sha256:xyz", "sha256:", ":abc"):
            with self.subTest(digest=digest):
                with self.assertRaisesRegex(ValueError, "malformed digest"):
                    extract_from_stages(f"FROM alpine@{digest}\n")


if __name__ == "__main__":
    unittest.main()
