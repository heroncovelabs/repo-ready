import unittest

from repo_ready.dockerfile_from_stage_extractor_a23p1_d23m2_133 import (
    DockerfileParseError,
    extract_from_stages,
)

DIGEST = "sha256:" + "a" * 64


class TestExtract(unittest.TestCase):
    def test_basic_and_named(self) -> None:
        s = extract_from_stages("FROM python:3.12 AS build\nfrom alpine\n")
        self.assertEqual([x.image for x in s], ["python", "alpine"])
        self.assertEqual(s[0].tag, "3.12")
        self.assertEqual(s[0].name, "build")
        self.assertIsNone(s[1].name)
        self.assertEqual([x.index for x in s], [0, 1])
        self.assertEqual(s[1].line, 2)

    def test_digest_and_registry_port(self) -> None:
        s = extract_from_stages(f"FROM localhost:5000/team/app:1@{DIGEST}\n")[0]
        self.assertEqual(s.image, "localhost:5000/team/app")
        self.assertEqual(s.tag, "1")
        self.assertEqual(s.digest, DIGEST)
        s = extract_from_stages("FROM localhost:5000/app\n")[0]
        self.assertIsNone(s.tag)
        self.assertEqual(s.image, "localhost:5000/app")

    def test_comments_and_continuations(self) -> None:
        text = "# FROM nope\n\nFROM \\\n  # note\n  --platform=linux/amd64 \\\n  debian AS base\nRUN echo FROM x\n"
        s = extract_from_stages(text)
        self.assertEqual(len(s), 1)
        self.assertEqual(s[0].platform, "linux/amd64")
        self.assertEqual(s[0].name, "base")
        self.assertEqual(s[0].line, 3)

    def test_variables_pass_through(self) -> None:
        s = extract_from_stages("ARG V=1\nFROM python:${V}-slim AS a\nFROM node:$N\nFROM ${B:-x/y}:${T:-1}\n")
        self.assertEqual((s[0].image, s[0].tag), ("python", "${V}-slim"))
        self.assertEqual(s[1].tag, "$N")
        self.assertEqual((s[2].image, s[2].tag), ("${B:-x/y}", "${T:-1}"))
        s = extract_from_stages("FROM img@${D}\n")
        self.assertEqual(s[0].digest, "${D}")

    def test_empty_and_no_from(self) -> None:
        self.assertEqual(extract_from_stages(""), [])
        self.assertEqual(extract_from_stages("# c\nRUN x\n"), [])

    def test_deterministic(self) -> None:
        t = "FROM a AS x\nFROM b AS y\n"
        self.assertEqual(extract_from_stages(t), extract_from_stages(t))

    def test_errors(self) -> None:
        bad = [
            "FROM\n",
            "FROM --bogus=1 alpine\n",
            "FROM --platform= alpine\n",
            "FROM alpine AS\n",
            "FROM alpine BUILD x\n",
            "FROM alpine AS a b\n",
            "FROM alpine AS -x\n",
            "FROM alpine@sha256:xyz\n",
            "FROM alpine:\n",
            "FROM a AS x\nFROM b AS X\n",
        ]
        for t in bad:
            with self.subTest(t=t):
                with self.assertRaises(DockerfileParseError):
                    extract_from_stages(t)
        with self.assertRaises(DockerfileParseError):
            extract_from_stages(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
