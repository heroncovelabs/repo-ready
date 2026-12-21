"""Tests for the Python module complexity ranker.

The ranker is a pure function over injected module sources, so every case is
an in-memory mapping of path to source text and nothing touches the disk.
"""

import json
import textwrap
import unittest

import repo_ready.python_module_complexity_ranker as module
from repo_ready.python_module_complexity_ranker import (
    ComplexityRanking,
    rank_module_complexity,
    render_markdown,
)


def src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def measure(source: str, **kwargs) -> dict[str, tuple[int, int]]:
    """Return qualname -> (complexity, length) for one module."""
    ranking = rank_module_complexity({"pkg/mod.py": src(source)}, **kwargs)
    return {f.qualname: (f.complexity, f.length) for f in ranking.functions}


def branchy(name: str, branches: int) -> str:
    """Return a function with ``branches`` sequential ``if`` statements."""
    body = "".join(f"    if x == {i}:\n        return {i}\n" for i in range(branches))
    return f"def {name}(x):\n{body}    return -1\n"


class TestPublicApi(unittest.TestCase):
    def test_exported_names(self) -> None:
        self.assertEqual(
            set(module.__all__),
            {
                "ComplexityRanking",
                "FunctionComplexity",
                "RefactorWave",
                "rank_module_complexity",
                "render_markdown",
            },
        )

    def test_empty_sources(self) -> None:
        ranking = rank_module_complexity({})
        self.assertIsInstance(ranking, ComplexityRanking)
        self.assertEqual(ranking.functions, ())
        self.assertEqual(ranking.candidates, ())
        self.assertEqual(ranking.waves, ())
        self.assertEqual(ranking.unparsable, ())
        self.assertEqual(
            (ranking.complexity_threshold, ranking.length_threshold, ranking.wave_size),
            (10, 50, 5),
        )


class TestComplexity(unittest.TestCase):
    def test_straight_line_function_is_one(self) -> None:
        self.assertEqual(measure("def f():\n    return 1\n"), {"f": (1, 2)})

    def test_branch_statements(self) -> None:
        source = """
        def f(xs):
            for x in xs:
                if x:
                    pass
                elif x is None:
                    pass
                else:
                    pass
            while xs:
                xs.pop()
            try:
                pass
            except ValueError:
                pass
            except KeyError:
                pass
            return 1 if xs else 2
        """
        # for, if, elif, while, two excepts, conditional expression.
        self.assertEqual(measure(source)["f"][0], 8)

    def test_async_constructs(self) -> None:
        source = """
        async def f(xs):
            async for x in xs:
                async with x:
                    pass
        """
        self.assertEqual(measure(source)["f"][0], 2)

    def test_boolean_operators_count_extra_operands(self) -> None:
        source = """
        def f(a, b, c, d):
            return (a and b and c) or d
        """
        self.assertEqual(measure(source)["f"][0], 4)

    def test_comprehensions_count_clauses_and_filters(self) -> None:
        source = """
        def f(rows):
            return [c for r in rows if r for c in r if c if c > 1]
        """
        # two for clauses plus three filters.
        self.assertEqual(measure(source)["f"][0], 6)

    def test_match_cases_skip_bare_wildcard(self) -> None:
        source = """
        def f(x):
            match x:
                case 1:
                    pass
                case [a, b]:
                    pass
                case _:
                    pass
        """
        self.assertEqual(measure(source)["f"][0], 3)

    def test_guarded_wildcard_counts(self) -> None:
        source = """
        def f(x):
            match x:
                case _ if x:
                    pass
                case _:
                    pass
        """
        self.assertEqual(measure(source)["f"][0], 2)

    def test_lambdas_count_toward_enclosing_function(self) -> None:
        source = """
        def f(xs):
            return sorted(xs, key=lambda x: 0 if x else 1)
        """
        self.assertEqual(measure(source)["f"][0], 2)

    def test_nested_scopes_are_measured_separately(self) -> None:
        source = """
        def outer(x):
            def inner(y):
                if y:
                    return y
                return 0
            class Local:
                def method(self):
                    while True:
                        break
            return inner(x)

        class Service:
            def handle(self, x):
                if x:
                    return 1
                return 2

            async def run(self):
                return None
        """
        self.assertEqual(
            measure(source),
            {
                "outer": (1, 10),
                "outer.inner": (2, 4),
                "outer.Local.method": (2, 3),
                "Service.handle": (2, 4),
                "Service.run": (1, 2),
            },
        )

    def test_length_excludes_decorators(self) -> None:
        source = """
        @decorator
        @other
        def f():
            x = 1
            return x
        """
        ranking = rank_module_complexity({"m.py": src(source)})
        (function,) = ranking.functions
        self.assertEqual((function.lineno, function.end_lineno, function.length), (3, 5, 3))

    def test_module_level_code_is_not_ranked(self) -> None:
        self.assertEqual(measure("if True:\n    x = [i for i in range(3)]\n"), {})

    def test_deeply_nested_code_does_not_hit_recursion_limit(self) -> None:
        depth = 80
        lines = ["def f(x):"]
        lines += ["    " * (level + 1) + "if x:" for level in range(depth)]
        lines.append("    " * (depth + 1) + "pass")
        self.assertEqual(measure("\n".join(lines) + "\n")["f"][0], depth + 1)


class TestCandidatesAndWaves(unittest.TestCase):
    def test_thresholds_are_exclusive(self) -> None:
        sources = {"a.py": branchy("at_limit", 9) + branchy("over_limit", 10)}
        ranking = rank_module_complexity(sources)
        by_name = {f.qualname: f for f in ranking.functions}
        self.assertEqual(by_name["at_limit"].complexity, 10)
        self.assertFalse(by_name["at_limit"].is_candidate)
        self.assertEqual(by_name["over_limit"].complexity, 11)
        self.assertEqual(by_name["over_limit"].reasons, ("complexity",))

    def test_length_reason(self) -> None:
        body = "".join(f"    x{i} = {i}\n" for i in range(5))
        ranking = rank_module_complexity(
            {"a.py": f"def long():\n{body}"}, length_threshold=5
        )
        (function,) = ranking.candidates
        self.assertEqual((function.length, function.reasons), (6, ("length",)))

    def test_both_reasons(self) -> None:
        ranking = rank_module_complexity(
            {"a.py": branchy("f", 3)}, complexity_threshold=2, length_threshold=3
        )
        self.assertEqual(ranking.candidates[0].reasons, ("complexity", "length"))

    def test_rank_order_and_tie_breaks(self) -> None:
        sources = {
            "b.py": branchy("b_three", 3) + branchy("b_one", 1),
            "a.py": branchy("a_three", 3) + "def a_flat():\n    return 0\n",
        }
        ranking = rank_module_complexity(sources)
        self.assertEqual(
            [(f.path, f.qualname) for f in ranking.functions],
            [("a.py", "a_three"), ("b.py", "b_three"), ("b.py", "b_one"), ("a.py", "a_flat")],
        )

    def test_waves_are_bounded_and_in_rank_order(self) -> None:
        sources = {
            f"pkg/m{i}.py": branchy(f"f{i}", 2 + i) for i in range(7)
        }
        ranking = rank_module_complexity(sources, complexity_threshold=1, wave_size=3)
        self.assertEqual([wave.number for wave in ranking.waves], [1, 2, 3])
        self.assertEqual(
            [[f.qualname for f in wave.functions] for wave in ranking.waves],
            [["f6", "f5", "f4"], ["f3", "f2", "f1"], ["f0"]],
        )
        self.assertEqual(ranking.waves[0].paths, ("pkg/m4.py", "pkg/m5.py", "pkg/m6.py"))
        self.assertEqual(len(ranking.candidates), 7)

    def test_no_candidates_means_no_waves(self) -> None:
        ranking = rank_module_complexity({"a.py": branchy("f", 2)})
        self.assertEqual(len(ranking.functions), 1)
        self.assertEqual(ranking.waves, ())

    def test_unparsable_modules_are_reported(self) -> None:
        ranking = rank_module_complexity(
            {
                "z_broken.py": "def f(:\n",
                "a_null.py": "x = 1\0\n",
                "ok.py": "def g():\n    pass\n",
            }
        )
        self.assertEqual(ranking.unparsable, ("a_null.py", "z_broken.py"))
        self.assertEqual([f.qualname for f in ranking.functions], ["g"])


class TestDeterminism(unittest.TestCase):
    def test_mapping_order_does_not_matter(self) -> None:
        items = [(f"m{i}.py", branchy(f"f{i}", i % 4)) for i in range(8)]
        forward = rank_module_complexity(dict(items), complexity_threshold=2)
        backward = rank_module_complexity(dict(reversed(items)), complexity_threshold=2)
        self.assertEqual(forward, backward)
        self.assertEqual(forward.to_dict(), backward.to_dict())

    def test_to_dict_is_json_ready(self) -> None:
        ranking = rank_module_complexity(
            {"a.py": branchy("f", 3), "bad.py": "("}, complexity_threshold=2
        )
        payload = json.loads(json.dumps(ranking.to_dict()))
        self.assertEqual(payload["candidate_count"], 1)
        self.assertEqual(payload["unparsable"], ["bad.py"])
        self.assertEqual(payload["waves"][0]["paths"], ["a.py"])
        self.assertEqual(
            payload["functions"][0],
            {
                "path": "a.py",
                "qualname": "f",
                "lineno": 1,
                "end_lineno": 8,
                "length": 8,
                "complexity": 4,
                "reasons": ["complexity"],
                "is_candidate": True,
            },
        )


class TestRenderMarkdown(unittest.TestCase):
    def test_render_with_waves(self) -> None:
        ranking = rank_module_complexity(
            {"a.py": branchy("f", 3), "bad.py": "("}, complexity_threshold=2
        )
        text = render_markdown(ranking)
        self.assertIn("# Refactor candidates for Graded waves", text)
        self.assertIn("## Wave 1", text)
        self.assertIn("| `f` | `a.py` | 1 | 4 | 8 | complexity |", text)
        self.assertIn("- `bad.py`", text)
        self.assertTrue(text.endswith("The Ormas team\n"))
        self.assertEqual(text, render_markdown(ranking))

    def test_render_without_candidates(self) -> None:
        text = render_markdown(rank_module_complexity({}))
        self.assertIn("No function exceeds the thresholds.", text)
        self.assertNotIn("## Wave", text)


class TestInvalidInput(unittest.TestCase):
    def test_sources_must_be_mapping(self) -> None:
        for value in (None, "def f(): pass", [("a.py", "")]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rank_module_complexity(value)

    def test_path_must_be_non_blank_string(self) -> None:
        with self.assertRaises(TypeError):
            rank_module_complexity({1: "x = 1"})
        with self.assertRaises(ValueError):
            rank_module_complexity({"  ": "x = 1"})

    def test_source_must_be_string(self) -> None:
        for value in (b"x = 1", None, 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rank_module_complexity({"a.py": value})

    def test_options_must_be_positive_integers(self) -> None:
        for name in ("complexity_threshold", "length_threshold", "wave_size"):
            for bad in (True, 1.5, "3", None):
                with self.subTest(name=name, value=bad), self.assertRaises(TypeError):
                    rank_module_complexity({}, **{name: bad})
            for bad in (0, -1):
                with self.subTest(name=name, value=bad), self.assertRaises(ValueError):
                    rank_module_complexity({}, **{name: bad})

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(TypeError) as caught:
            rank_module_complexity({"a.py": secret.encode()})
        self.assertNotIn(secret, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
