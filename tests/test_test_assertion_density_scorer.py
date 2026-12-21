import textwrap
import unittest

from repo_ready.test_assertion_density_scorer import (
    EMPTY_BODY,
    NO_ASSERTIONS,
    SIGNATURE,
    render_markdown,
    score_source,
    score_sources,
)


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class DiscoveryTests(unittest.TestCase):
    def test_module_level_and_class_methods_are_discovered(self) -> None:
        report = score_source(
            _src(
                """
                def test_top():
                    assert True

                async def test_async():
                    assert True

                class TestGroup:
                    def test_method(self):
                        assert True

                    def helper(self):
                        pass

                class Helper:
                    def test_not_collected(self):
                        pass

                def helper():
                    pass
                """
            ),
            "tests/test_mod.py",
        )
        self.assertEqual(
            [t.name for t in report.tests],
            ["test_top", "test_async", "TestGroup.test_method"],
        )
        self.assertEqual([t.line for t in report.tests], [1, 4, 8])
        self.assertEqual(report.findings, ())

    def test_nested_function_is_not_a_test(self) -> None:
        report = score_source(
            _src(
                """
                def test_outer():
                    def test_inner():
                        pass
                    assert test_inner is not None
                """
            )
        )
        self.assertEqual([t.name for t in report.tests], ["test_outer"])


class AssertionCountingTests(unittest.TestCase):
    def _count(self, body: str) -> int:
        source = "def test_x():\n" + textwrap.indent(_src(body), "    ")
        (stats,) = score_source(source).tests
        return stats.assertions

    def test_assert_statements(self) -> None:
        self.assertEqual(self._count("assert 1\nassert 2\n"), 2)

    def test_assert_inside_control_flow(self) -> None:
        self.assertEqual(self._count("for i in range(3):\n    if i:\n        assert i\n"), 1)

    def test_unittest_and_mock_assert_methods(self) -> None:
        body = "self.assertEqual(1, 1)\nmock.assert_called_once_with(2)\n"
        self.assertEqual(self._count(body), 2)

    def test_local_assert_helper(self) -> None:
        self.assertEqual(self._count("assert_valid(payload)\n"), 1)

    def test_pytest_helpers(self) -> None:
        body = (
            "with pytest.raises(ValueError):\n    int('x')\n"
            "with pytest.warns(UserWarning):\n    warn()\n"
            "pytest.fail('boom')\n"
            "with raises(KeyError):\n    d['k']\n"
        )
        self.assertEqual(self._count(body), 4)

    def test_non_pytest_raises_attribute_is_not_counted(self) -> None:
        self.assertEqual(self._count("other.raises(ValueError)\n"), 0)

    def test_nested_scopes_are_not_counted(self) -> None:
        body = (
            "def check():\n    assert False\n"
            "class Inner:\n    def m(self):\n        assert False\n"
            "f = lambda: assert_valid(1)\n"
        )
        self.assertEqual(self._count(body), 0)

    def test_subscript_call_is_ignored(self) -> None:
        self.assertEqual(self._count("handlers['a']()\n"), 0)


class FindingTests(unittest.TestCase):
    def test_empty_body_variants(self) -> None:
        report = score_source(
            _src(
                '''
                def test_pass():
                    pass

                def test_ellipsis():
                    ...

                def test_docstring_only():
                    """Nothing here yet."""

                def test_docstring_and_pass():
                    """Placeholder."""
                    pass
                '''
            ),
            "tests/test_empty.py",
        )
        self.assertEqual([f.kind for f in report.findings], [EMPTY_BODY] * 4)
        self.assertEqual(report.findings[0].path, "tests/test_empty.py")
        self.assertIn("empty body", report.findings[0].message)
        self.assertEqual(report.score, 0.0)

    def test_assertion_free_body(self) -> None:
        report = score_source(
            _src(
                """
                def test_calls_only():
                    result = compute()
                    print(result)
                """
            )
        )
        (finding,) = report.findings
        self.assertEqual(finding.kind, NO_ASSERTIONS)
        self.assertEqual(finding.name, "test_calls_only")
        self.assertEqual(finding.line, 1)
        self.assertEqual(finding.message, "test_calls_only contains no assertions")

    def test_pass_with_assert_is_not_flagged(self) -> None:
        report = score_source("def test_x():\n    pass\n    assert 1\n")
        self.assertEqual(report.findings, ())


class MetricTests(unittest.TestCase):
    def test_density_and_mean(self) -> None:
        report = score_source(
            _src(
                """
                def test_a():
                    x = 1
                    assert x
                    assert x == 1

                def test_b():
                    pass
                """
            )
        )
        a, b = report.tests
        self.assertEqual((a.assertions, a.statements, a.density), (2, 3, 0.667))
        self.assertEqual((b.assertions, b.statements, b.density), (0, 0, 0.0))
        self.assertEqual(report.total_assertions, 2)
        self.assertEqual(report.mean_assertions, 1.0)
        self.assertEqual(report.score, 50.0)

    def test_no_tests(self) -> None:
        report = score_source("import os\n")
        self.assertEqual(report.tests, ())
        self.assertEqual(report.mean_assertions, 0.0)
        self.assertEqual(report.score, 100.0)

    def test_deterministic(self) -> None:
        source = "def test_a():\n    pass\ndef test_b():\n    assert 1\n"
        self.assertEqual(score_source(source, "t.py"), score_source(source, "t.py"))


class MultiModuleTests(unittest.TestCase):
    def test_sources_are_ordered_by_path(self) -> None:
        report = score_sources(
            {
                "tests/test_z.py": "def test_z():\n    pass\n",
                "tests/test_a.py": "def test_a():\n    x = 1\n",
            }
        )
        self.assertEqual(
            [(f.path, f.kind) for f in report.findings],
            [("tests/test_a.py", NO_ASSERTIONS), ("tests/test_z.py", EMPTY_BODY)],
        )

    def test_empty_mapping(self) -> None:
        self.assertEqual(score_sources({}).score, 100.0)


class InvalidInputTests(unittest.TestCase):
    def test_non_str_source(self) -> None:
        with self.assertRaises(TypeError):
            score_source(b"def test_x(): pass")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            score_source(None)  # type: ignore[arg-type]

    def test_bad_path(self) -> None:
        with self.assertRaises(TypeError):
            score_source("", 3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            score_source("", "   ")

    def test_syntax_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "broken.py: not valid Python"):
            score_source("def test_x(:\n", "broken.py")

    def test_sources_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            score_sources([("a.py", "")])  # type: ignore[arg-type]

    def test_sources_bad_key_and_value(self) -> None:
        with self.assertRaises(TypeError):
            score_sources({1: ""})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            score_sources({"a.py": 1})  # type: ignore[dict-item]


class RenderTests(unittest.TestCase):
    def test_markdown_with_findings(self) -> None:
        report = score_source("def test_x():\n    pass\n", "tests/test_x.py")
        text = render_markdown(report)
        self.assertIn("# Graded test assertion density", text)
        self.assertIn("- Graded score: 0.0/100", text)
        self.assertIn("`tests/test_x.py:1` empty_body", text)
        self.assertTrue(text.rstrip().endswith(f"-- {SIGNATURE}"))
        self.assertEqual(SIGNATURE, "The Ormas team")

    def test_markdown_without_findings(self) -> None:
        text = render_markdown(score_source("def test_x():\n    assert 1\n"))
        self.assertIn("No empty or assertion-free tests found.", text)
        self.assertIn("- Graded score: 100.0/100", text)


if __name__ == "__main__":
    unittest.main()
