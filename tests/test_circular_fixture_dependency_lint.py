"""Unit tests for repo_ready.circular_fixture_dependency_lint.

Every case is expressed as an in-memory ``path -> source`` mapping, so nothing
touches the disk, the clock, or the network.  Fixtures in the sample sources
are named after their role (``base``, ``middle``, ``top``, ``alpha``,
``beta``), so the tests stay readable without personal names.
"""

from __future__ import annotations

import dataclasses
import json
import textwrap
import unittest

from repo_ready.circular_fixture_dependency_lint import (
    DUPLICATE_FIXTURE,
    NO_FIXTURE,
    PARSE_ERROR,
    FixtureCycle,
    FixtureDeclaration,
    FixtureDiagnostic,
    FixtureLintResult,
    FixtureOptOut,
    FixtureUsage,
    lint_fixture_cycles,
)


def source(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def conftest(text: str) -> dict[str, str]:
    return {"tests/conftest.py": source(text)}


def cycle_names(result: FixtureLintResult) -> list[tuple[str, ...]]:
    return [cycle.fixtures for cycle in result.cycles]


class TestPublicApi(unittest.TestCase):
    def test_exported_names(self) -> None:
        import repo_ready.circular_fixture_dependency_lint as module

        self.assertEqual(
            set(module.__all__),
            {
                "DUPLICATE_FIXTURE",
                "NO_FIXTURE",
                "PARSE_ERROR",
                "FixtureCycle",
                "FixtureDeclaration",
                "FixtureDiagnostic",
                "FixtureLintResult",
                "FixtureOptOut",
                "FixtureUsage",
                "lint_fixture_cycles",
            },
        )

    def test_constants(self) -> None:
        self.assertEqual(NO_FIXTURE, "NoFixture")
        self.assertEqual(PARSE_ERROR, "parse-error")
        self.assertEqual(DUPLICATE_FIXTURE, "duplicate-fixture")

    def test_empty_mapping_is_clean(self) -> None:
        result = lint_fixture_cycles({})
        self.assertTrue(result.ok)
        self.assertEqual(result, FixtureLintResult())
        self.assertEqual(result.fixture_names, ())
        self.assertEqual(result.cycles, ())
        self.assertEqual(result.usages, ())
        self.assertEqual(result.diagnostics, ())


class TestCleanGraphs(unittest.TestCase):
    def test_no_fixtures_at_all(self) -> None:
        result = lint_fixture_cycles({"tests/test_plain.py": "def test_ok():\n    assert True\n"})
        self.assertTrue(result.ok)
        self.assertEqual(result.fixture_names, ())

    def test_linear_chain_has_no_cycle(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def base():
                    return 1

                @pytest.fixture
                def middle(base):
                    return base

                @pytest.fixture
                def top(middle):
                    return middle
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.fixture_names, ("base", "middle", "top"))
        self.assertEqual(result.fixtures[0].dependencies, ())
        self.assertIn(("top", ("middle",)), [(f.name, f.dependencies) for f in result.fixtures])

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def base():
                    return 1

                @pytest.fixture
                def left(base):
                    return base

                @pytest.fixture
                def right(base):
                    return base

                @pytest.fixture
                def top(left, right):
                    return (left, right)
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.cycles, ())

    def test_undecorated_helper_is_ignored(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                def helper(a):
                    return a

                def test_helper_style(helper):
                    pass
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.fixture_names, ())

    def test_fixture_with_no_parameters(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def solo():
                    return 1
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.fixtures, (FixtureDeclaration("tests/conftest.py", 4, "solo", ()),))
        self.assertFalse(result.fixtures[0].is_test)


class TestBasicCycles(unittest.TestCase):
    def test_two_fixture_cycle(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertFalse(result.ok)
        self.assertEqual(
            result.cycles,
            (
                FixtureCycle(
                    fixtures=("alpha", "beta"),
                    edges=(("alpha", "beta"), ("beta", "alpha")),
                ),
            ),
        )
        self.assertEqual(result.participants, ("alpha", "beta"))

    def test_three_fixture_cycle(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def one(two):
                    return two

                @pytest.fixture
                def two(three):
                    return three

                @pytest.fixture
                def three(one):
                    return one
                """
            )
        )
        self.assertEqual(cycle_names(result), [("one", "three", "two")])
        self.assertEqual(
            result.cycles[0].edges,
            (("one", "two"), ("three", "one"), ("two", "three")),
        )

    def test_self_requesting_fixture_is_a_cycle(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def loop(loop):
                    return loop
                """
            )
        )
        self.assertEqual(
            result.cycles,
            (FixtureCycle(fixtures=("loop",), edges=(("loop", "loop"),)),),
        )
        self.assertEqual(result.participants, ("loop",))

    def test_non_participating_fixture_is_not_reported(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha

                @pytest.fixture
                def bystander():
                    return 1
                """
            )
        )
        self.assertEqual(result.participants, ("alpha", "beta"))
        self.assertEqual(result.fixture_names, ("alpha", "beta", "bystander"))

    def test_fixture_outside_cycle_that_uses_a_member_is_not_a_participant(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha

                @pytest.fixture
                def consumer(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(result.participants, ("alpha", "beta"))
        self.assertEqual(
            [(usage.kind, usage.name) for usage in result.usages],
            [("fixture", "alpha"), ("fixture", "beta")],
        )

    def test_multiple_independent_cycles_are_sorted(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def q(r):
                    return r

                @pytest.fixture
                def r(q):
                    return q

                @pytest.fixture
                def a(b):
                    return b

                @pytest.fixture
                def b(a):
                    return a
                """
            )
        )
        self.assertEqual(cycle_names(result), [("a", "b"), ("q", "r")])
        self.assertEqual(result.participants, ("a", "b", "q", "r"))

    def test_one_way_bridge_between_two_cycles_stays_two_components(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def a(b):
                    return b

                @pytest.fixture
                def b(a, c):
                    return (a, c)

                @pytest.fixture
                def c(d):
                    return d

                @pytest.fixture
                def d(c):
                    return c
                """
            )
        )
        self.assertEqual(cycle_names(result), [("a", "b"), ("c", "d")])
        self.assertEqual(result.cycles[0].edges, (("a", "b"), ("b", "a")))
        self.assertEqual(result.cycles[1].edges, (("c", "d"), ("d", "c")))

    def test_bridge_inside_one_strongly_connected_component(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def a(b):
                    return b

                @pytest.fixture
                def b(a, c):
                    return (a, c)

                @pytest.fixture
                def c(d, a):
                    return (d, a)

                @pytest.fixture
                def d(c):
                    return c
                """
            )
        )
        self.assertEqual(cycle_names(result), [("a", "b", "c", "d")])
        self.assertEqual(
            result.cycles[0].edges,
            (("a", "b"), ("b", "a"), ("b", "c"), ("c", "a"), ("c", "d"), ("d", "c")),
        )

    def test_cycle_edges_only_include_component_members(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def base():
                    return 1

                @pytest.fixture
                def alpha(beta, base):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(result.cycles[0].edges, (("alpha", "beta"), ("beta", "alpha")))


class TestFixtureDecoration(unittest.TestCase):
    def test_bare_fixture_decorator(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                from pytest import fixture

                @fixture
                def alpha(beta):
                    return beta

                @fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_called_and_parenthesised_decorators(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture(scope="session")
                def alpha(beta):
                    return beta

                @pytest.fixture()
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_import_alias_for_fixture_decorator(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest
                from pytest import fixture as fx

                @fx
                def alpha(beta):
                    return beta

                @fx(scope="module")
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_module_alias_for_pytest(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest as pt

                @pt.fixture
                def alpha(beta):
                    return beta

                @pt.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_assigned_module_alias(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                tools = pytest

                @tools.fixture
                def alpha(beta):
                    return beta

                @tools.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_async_fixture_is_recognised(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                async def alpha(beta):
                    return beta

                @pytest.fixture
                async def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_named_fixture_uses_name_keyword(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture(name="client")
                def _client(server):
                    return server

                @pytest.fixture
                def server(client):
                    return client
                """
            )
        )
        self.assertEqual(cycle_names(result), [("client", "server")])
        self.assertEqual(result.fixture_names, ("client", "server"))

    def test_non_literal_name_keyword_falls_back_to_function_name(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture(name=compute_name())
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_blank_name_keyword_falls_back_to_function_name(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture(name="   ")
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_non_pytest_decorator_is_not_a_fixture(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import functools

                @functools.lru_cache
                def alpha(beta):
                    return beta
                """
            )
        )
        self.assertEqual(result.fixture_names, ())
        self.assertTrue(result.ok)

    def test_plain_attribute_decorator_is_not_a_fixture(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import helpers

                @helpers.fixture
                def alpha(beta):
                    return beta

                @helpers.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(result.fixture_names, ())
        self.assertTrue(result.ok)

    def test_method_fixture_inside_a_class(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                class TestSuite:
                    @pytest.fixture
                    def alpha(self, beta):
                        return beta

                    @pytest.fixture
                    def beta(self, alpha):
                        return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])
        self.assertEqual(
            [(f.name, f.dependencies) for f in result.fixtures],
            [("alpha", ("beta",)), ("beta", ("alpha",))],
        )

    def test_classmethod_receiver_is_not_a_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                class TestSuite:
                    @classmethod
                    @pytest.fixture
                    def alpha(cls, beta):
                        return beta

                    @classmethod
                    @pytest.fixture
                    def beta(cls, alpha):
                        return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_fixture_declared_inside_if_block(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                if True:
                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_nested_function_fixture_is_found(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                def register():
                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])


class TestSignatureRequests(unittest.TestCase):
    def test_parameter_with_default_is_not_a_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta=None):
                    return beta

                @pytest.fixture
                def beta(alpha=None):
                    return alpha
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual([f.dependencies for f in result.fixtures], [(), ()])

    def test_ellipsis_default_is_not_a_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta=...):
                    return beta

                @pytest.fixture
                def beta(alpha=...):
                    return alpha
                """
            )
        )
        self.assertTrue(result.ok)

    def test_keyword_only_parameter_is_a_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(*, beta):
                    return beta

                @pytest.fixture
                def beta(*, alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_positional_only_parameter_is_a_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta, /):
                    return beta

                @pytest.fixture
                def beta(alpha, /):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_variadic_parameters_are_ignored(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(*args, **kwargs):
                    return (args, kwargs)

                @pytest.fixture
                def beta(*, alpha, **kwargs):
                    return alpha
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.fixtures[0].dependencies, ())
        self.assertEqual(result.fixtures[1].dependencies, ("alpha",))

    def test_annotations_still_request_the_parameter(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta: "Dep") -> "Dep":
                    return beta

                @pytest.fixture
                def beta(alpha: "Dep") -> "Dep":
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_request_parameter_is_an_ordinary_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def request(alpha):
                    return alpha

                @pytest.fixture
                def alpha(request):
                    return request
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "request")])

    def test_self_and_cls_only_skipped_as_the_first_parameter(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(self, beta):
                    return beta

                @pytest.fixture
                def beta(self, alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])

    def test_dependencies_keep_signature_order_without_duplicates(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha():
                    return 1

                @pytest.fixture
                def beta():
                    return 2

                @pytest.fixture
                def gamma(zeta, beta, alpha, beta):
                    return (zeta, beta, alpha)
                """
            )
        )
        gamma = next(f for f in result.fixtures if f.name == "gamma")
        self.assertEqual(gamma.dependencies, ("zeta", "beta", "alpha"))


class TestNoFixtureOptOut(unittest.TestCase):
    def test_opt_out_annotation_removes_the_request(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest
                from convenient import NoFixture

                @pytest.fixture
                def alpha(beta: NoFixture):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertTrue(result.ok)
        alpha = next(f for f in result.fixtures if f.name == "alpha")
        self.assertEqual(alpha.dependencies, ())
        self.assertEqual(
            result.opt_outs,
            (
                FixtureOptOut(
                    fixture="beta",
                    path="tests/conftest.py",
                    line=5,
                    message=(
                        "fixture 'alpha' opts out of fixture 'beta' "
                        "with the NoFixture annotation"
                    ),
                ),
            ),
        )

    def test_opt_out_string_annotation(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta: "NoFixture"):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.opt_outs[0].fixture, "beta")

    def test_opt_out_dotted_annotation(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest
                from convenient import annotations

                @pytest.fixture
                def alpha(beta: annotations.NoFixture):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertTrue(result.ok)

    def test_opt_out_of_a_name_that_is_not_a_fixture_is_not_reported(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest
                from convenient import NoFixture

                @pytest.fixture
                def alpha(beta: NoFixture):
                    return beta
                """
            )
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.opt_outs, ())
        self.assertEqual(result.fixtures[0].dependencies, ())

    def test_opt_out_on_a_test_parameter(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/test_use.py": source(
                    """
                    from convenient import NoFixture

                    def test_uses_alpha(alpha, beta: NoFixture):
                        assert alpha
                    """
                ),
            }
        )
        test_usage = result.test_usages[0]
        self.assertEqual(test_usage.dependencies, ("alpha",))
        self.assertEqual(
            [(item.fixture, item.path, item.line) for item in result.opt_outs],
            [("beta", "tests/test_use.py", 3)],
        )


class TestMultipleFiles(unittest.TestCase):
    def test_conftest_fixture_cannot_request_a_test_module_fixture(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def shared(session):
                        return session
                    """
                ),
                "tests/test_mod.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def session(shared):
                        return shared
                    """
                ),
            }
        )
        # pytest makes conftest fixtures visible to test modules, never the
        # reverse, so the two files cannot form a cycle.
        self.assertTrue(result.ok)
        self.assertEqual(result.fixture_names, ("session", "shared"))

    def test_cycle_inside_a_test_module_is_found(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def shared():
                        return 1
                    """
                ),
                "tests/test_mod.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha

                    def test_alpha(alpha):
                        assert alpha
                    """
                ),
            }
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])
        self.assertEqual(
            [(usage.name, usage.path) for usage in result.test_usages],
            [("test_alpha", "tests/test_mod.py")],
        )

    def test_conftest_fixture_cannot_see_test_module_fixture(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(helper):
                        return helper
                    """
                ),
                "tests/test_mod.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def helper(alpha):
                        return alpha
                    """
                ),
            }
        )
        self.assertTrue(result.ok)

    def test_sibling_conftest_is_not_visible(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/a/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/b/test_use.py": "def test_use(alpha):\n    pass\n",
            }
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])
        self.assertEqual(result.test_usages, ())

    def test_ancestor_conftest_cycle_with_test_in_subdirectory(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/unit/test_deep.py": "def test_deep(alpha):\n    pass\n",
            }
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])
        self.assertEqual(
            [(usage.name, usage.path) for usage in result.test_usages],
            [("test_deep", "tests/unit/test_deep.py")],
        )

    def test_subconftest_fixture_sees_ancestor_conftest_fixture(self) -> None:
        result = lint_fixture_cycles(
            {
                "conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def root_fixture(pkg_fixture):
                        return pkg_fixture
                    """
                ),
                "pkg/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def pkg_fixture(root_fixture):
                        return root_fixture
                    """
                ),
            }
        )
        # The root conftest cannot see the sub-directory conftest fixture, so
        # no cycle exists.
        self.assertTrue(result.ok)

    def test_subconftest_shadowing_an_ancestor_fixture(self) -> None:
        result = lint_fixture_cycles(
            {
                "conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def shared(other):
                        return other

                    @pytest.fixture
                    def other(shared):
                        return shared
                    """
                ),
                "pkg/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def shared(shared):
                        return shared
                    """
                ),
            }
        )
        self.assertEqual(cycle_names(result), [("other", "shared"), ("shared",)])
        self.assertEqual(result.participants, ("other", "shared"))

    def test_same_names_in_two_independent_conftests_are_two_cycles(self) -> None:
        body = """
            import pytest

            @pytest.fixture
            def alpha(beta):
                return beta

            @pytest.fixture
            def beta(alpha):
                return alpha
        """
        result = lint_fixture_cycles(
            {"tests/one/conftest.py": source(body), "tests/two/conftest.py": source(body)}
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta"), ("alpha", "beta")])
        self.assertEqual(
            [cycle.edges for cycle in result.cycles],
            [(("alpha", "beta"), ("beta", "alpha"))] * 2,
        )

    def test_multi_file_result_is_independent_of_mapping_order(self) -> None:
        sources = {
            "tests/conftest.py": source(
                """
                import pytest

                @pytest.fixture
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            ),
            "tests/test_mod.py": "def test_alpha(alpha):\n    pass\n",
            "tests/test_broken.py": "def broken(:\n",
        }
        forward = lint_fixture_cycles(sources)
        backward = lint_fixture_cycles(dict(reversed(list(sources.items()))))
        self.assertEqual(forward, backward)
        self.assertEqual(forward.cycles, backward.cycles)
        self.assertEqual(forward.diagnostics, backward.diagnostics)


class TestUsages(unittest.TestCase):
    def test_cycle_member_fixture_gets_a_fixture_usage(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha
                """
            )
        )
        self.assertEqual(
            result.usages,
            (
                FixtureUsage(
                    kind="fixture",
                    name="alpha",
                    path="tests/conftest.py",
                    line=4,
                    dependencies=("beta",),
                    cycle=("alpha", "beta"),
                    message="fixture 'alpha' requests 'beta' in the fixture cycle alpha, beta",
                ),
                FixtureUsage(
                    kind="fixture",
                    name="beta",
                    path="tests/conftest.py",
                    line=8,
                    dependencies=("alpha",),
                    cycle=("alpha", "beta"),
                    message="fixture 'beta' requests 'alpha' in the fixture cycle alpha, beta",
                ),
            ),
        )
        self.assertEqual(result.fixture_usages, result.usages)
        self.assertEqual(result.test_usages, ())

    def test_test_function_that_requests_a_cycle_member_is_reported(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/test_use.py": source(
                    """
                    def test_direct(alpha):
                        assert alpha

                    def test_indirect(unrelated):
                        assert unrelated

                    def helper(alpha):
                        return alpha
                    """
                ),
            }
        )
        self.assertEqual(
            [(usage.name, usage.path, usage.line) for usage in result.test_usages],
            [("test_direct", "tests/test_use.py", 1)],
        )
        self.assertEqual(result.test_usages[0].kind, "test")
        self.assertEqual(result.test_usages[0].dependencies, ("alpha",))
        self.assertEqual(result.test_usages[0].cycle, ("alpha", "beta"))

    def test_usages_are_sorted_by_path_then_line(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/test_a.py": "def test_a(alpha):\n    pass\n",
                "tests/test_b.py": "def test_b(beta):\n    pass\n",
            }
        )
        keys = [(usage.path, usage.line) for usage in result.usages]
        self.assertEqual(keys, sorted(keys))

    def test_participant_with_two_cycles_gets_a_usage_for_each(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def bridge(left, right):
                    return (left, right)

                @pytest.fixture
                def left(bridge):
                    return bridge

                @pytest.fixture
                def right(bridge):
                    return bridge
                """
            )
        )
        self.assertEqual(cycle_names(result), [("bridge", "left", "right")])
        self.assertEqual(len(result.usages), 3)

    def test_messages_mention_names_and_cycle(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/test_use.py": "def test_use(beta):\n    pass\n",
            }
        )
        usage = next(u for u in result.usages if u.kind == "test")
        self.assertIn("'test_use'", usage.message)
        self.assertIn("'beta'", usage.message)
        self.assertIn("alpha, beta", usage.message)


class TestDiagnostics(unittest.TestCase):
    def test_syntax_error_is_reported_not_raised(self) -> None:
        result = lint_fixture_cycles({"tests/broken.py": "def broken(:\n    pass\n"})
        self.assertFalse(result.ok)
        self.assertEqual(len(result.diagnostics), 1)
        diagnostic = result.diagnostics[0]
        self.assertEqual(diagnostic.kind, PARSE_ERROR)
        self.assertEqual(diagnostic.path, "tests/broken.py")
        self.assertIsInstance(diagnostic.line, int)
        self.assertGreaterEqual(diagnostic.line, 1)
        self.assertIn("could not parse source", diagnostic.message)

    def test_parse_error_line_is_recorded(self) -> None:
        result = lint_fixture_cycles({"tests/broken.py": "x = 1\ny = 2\ndef broken(:\n    pass\n"})
        self.assertEqual(result.diagnostics[0].line, 3)

    def test_syntax_error_does_not_hide_other_sources(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/broken.py": "def broken(:\n",
            }
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])
        self.assertEqual([d.kind for d in result.diagnostics], [PARSE_ERROR])

    def test_duplicate_fixture_keeps_first_and_reports_later(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def alpha(beta):
                    return beta

                @pytest.fixture
                def beta(alpha):
                    return alpha

                @pytest.fixture
                def alpha():
                    return 1
                """
            )
        )
        self.assertEqual(cycle_names(result), [("alpha", "beta")])
        self.assertEqual(
            [(d.kind, d.path, d.line) for d in result.diagnostics],
            [(DUPLICATE_FIXTURE, "tests/conftest.py", 12)],
        )
        self.assertIn("'alpha'", result.diagnostics[0].message)
        self.assertIn("first on line 4", result.diagnostics[0].message)
        self.assertEqual(
            [(f.name, f.line) for f in result.fixtures],
            [("alpha", 4), ("beta", 8)],
        )

    def test_duplicate_test_function_names_are_allowed(self) -> None:
        result = lint_fixture_cycles(
            {"tests/test_mod.py": "def test_same():\n    pass\n\n\ndef test_same():\n    pass\n"}
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())
        self.assertEqual(len(result.fixtures), 2)

    def test_to_dict_carries_diagnostics(self) -> None:
        result = lint_fixture_cycles({"tests/broken.py": "def broken(:\n"})
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(payload["diagnostics"][0]["kind"], PARSE_ERROR)
        self.assertEqual(payload["diagnostics"][0]["path"], "tests/broken.py")


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_is_a_type_error(self) -> None:
        for bad in (None, [], "tests/conftest.py", 3, ("tests/conftest.py",)):
            with self.subTest(sources=bad), self.assertRaises(TypeError):
                lint_fixture_cycles(bad)  # type: ignore[arg-type]

    def test_non_string_path_or_source_is_a_type_error(self) -> None:
        bad_mappings = [
            {b"tests/conftest.py": ""},
            {3: ""},
            {None: ""},
            {"tests/conftest.py": None},
            {"tests/conftest.py": b""},
            {"tests/conftest.py": 3},
        ]
        for sources in bad_mappings:
            with self.subTest(sources=sources), self.assertRaises(TypeError):
                lint_fixture_cycles(sources)  # type: ignore[arg-type]

    def test_bad_paths_are_rejected(self) -> None:
        bad_paths = [
            "",
            "   ",
            "/abs/conftest.py",
            "\\windows\\path.py",
            "tests\\conftest.py",
            "../conftest.py",
            "tests/../conftest.py",
            "tests/./conftest.py",
            "./tests/conftest.py",
            "tests//conftest.py",
            "tests/conftest.py/",
            "tests/conftest.py\0",
        ]
        for path in bad_paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                lint_fixture_cycles({path: ""})

    def test_valid_paths_are_accepted(self) -> None:
        for path in ("conftest.py", "tests/conftest.py", "a/b/c_d.py"):
            with self.subTest(path=path):
                self.assertTrue(lint_fixture_cycles({path: ""}).ok)

    def test_invalid_input_does_not_raise_value_errors_for_sources(self) -> None:
        # Only structural input errors raise; bad source text becomes a diagnostic.
        result = lint_fixture_cycles({"tests/conftest.py": "this is not python !!!"})
        self.assertFalse(result.ok)
        self.assertEqual(result.diagnostics[0].kind, PARSE_ERROR)

    def test_empty_source_is_accepted(self) -> None:
        result = lint_fixture_cycles({"tests/conftest.py": ""})
        self.assertTrue(result.ok)
        self.assertEqual(result.diagnostics, ())


class TestResultModel(unittest.TestCase):
    def _result(self) -> FixtureLintResult:
        return lint_fixture_cycles(
            {
                "tests/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha(beta):
                        return beta

                    @pytest.fixture
                    def beta(alpha):
                        return alpha
                    """
                ),
                "tests/test_use.py": "def test_use(beta):\n    pass\n",
            }
        )

    def test_result_is_frozen_and_hashable(self) -> None:
        result = self._result()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.cycles = ()  # type: ignore[misc]
        self.assertEqual(hash(result), hash(self._result()))

    def test_to_dict_is_json_ready(self) -> None:
        result = self._result()
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(
            payload["sources"], ["tests/conftest.py", "tests/test_use.py"]
        )
        self.assertEqual(payload["fixture_names"], ["alpha", "beta"])
        self.assertEqual(payload["participants"], ["alpha", "beta"])
        self.assertEqual(
            payload["cycles"],
            [{"fixtures": ["alpha", "beta"], "edges": [["alpha", "beta"], ["beta", "alpha"]]}],
        )
        self.assertEqual(payload["usages"][0]["kind"], "fixture")
        self.assertEqual(payload["usages"][-1]["kind"], "test")
        self.assertEqual(payload["diagnostics"], [])
        self.assertEqual(payload["opt_outs"], [])

    def test_diagnostic_to_dict(self) -> None:
        diagnostic = FixtureDiagnostic(
            kind=PARSE_ERROR, path="tests/broken.py", line=2, message="bad"
        )
        self.assertEqual(
            diagnostic.to_dict(),
            {"kind": PARSE_ERROR, "path": "tests/broken.py", "line": 2, "message": "bad"},
        )

    def test_cycle_to_dict(self) -> None:
        cycle = FixtureCycle(fixtures=("a", "b"), edges=(("a", "b"), ("b", "a")))
        self.assertEqual(
            cycle.to_dict(),
            {"fixtures": ["a", "b"], "edges": [["a", "b"], ["b", "a"]]},
        )

    def test_opt_out_to_dict(self) -> None:
        opt_out = FixtureOptOut(fixture="alpha", path="tests/conftest.py", line=4, message="m")
        self.assertEqual(
            opt_out.to_dict(),
            {"fixture": "alpha", "path": "tests/conftest.py", "line": 4, "message": "m"},
        )

    def test_usage_to_dict(self) -> None:
        usage = FixtureUsage(
            kind="test",
            name="test_use",
            path="tests/test_use.py",
            line=1,
            dependencies=("beta",),
            cycle=("alpha", "beta"),
            message="m",
        )
        self.assertEqual(
            usage.to_dict(),
            {
                "kind": "test",
                "name": "test_use",
                "path": "tests/test_use.py",
                "line": 1,
                "dependencies": ["beta"],
                "cycle": ["alpha", "beta"],
                "message": "m",
            },
        )

    def test_declaration_is_frozen(self) -> None:
        declaration = FixtureDeclaration(path="tests/conftest.py", line=1, name="alpha")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            declaration.name = "beta"  # type: ignore[misc]

    def test_ok_flag(self) -> None:
        self.assertTrue(FixtureLintResult().ok)
        self.assertFalse(self._result().ok)
        self.assertFalse(
            FixtureLintResult(diagnostics=(FixtureDiagnostic(PARSE_ERROR, "a.py", 1, "bad"),)).ok
        )
        self.assertFalse(
            FixtureLintResult(cycles=(FixtureCycle(fixtures=("a",), edges=(("a", "a"),)),)).ok
        )


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_return_equal_results(self) -> None:
        sources = conftest(
            """
            import pytest

            @pytest.fixture
            def alpha(beta):
                return beta

            @pytest.fixture
            def beta(alpha):
                return alpha
            """
        )
        first = lint_fixture_cycles(sources)
        second = lint_fixture_cycles(sources)
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_fixtures_are_sorted_by_name_then_path_then_line(self) -> None:
        result = lint_fixture_cycles(
            {
                "tests/b/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def zeta():
                        return 1

                    @pytest.fixture
                    def alpha():
                        return 1
                    """
                ),
                "tests/a/conftest.py": source(
                    """
                    import pytest

                    @pytest.fixture
                    def alpha():
                        return 1
                    """
                ),
            }
        )
        keys = [(f.name, f.path, f.line) for f in result.fixtures]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(result.fixture_names, ("alpha", "zeta"))

    def test_diagnostics_are_sorted(self) -> None:
        result = lint_fixture_cycles(
            {"tests/b.py": "def broken(:\n", "tests/a.py": "def broken(:\n"}
        )
        self.assertEqual([d.path for d in result.diagnostics], ["tests/a.py", "tests/b.py"])

    def test_cycles_sorted_by_names(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def z(z):
                    return z

                @pytest.fixture
                def a(a):
                    return a
                """
            )
        )
        self.assertEqual(cycle_names(result), [("a",), ("z",)])


class TestComplexGraphs(unittest.TestCase):
    def test_long_chain_does_not_recurse(self) -> None:
        lines = ["import pytest", ""]
        count = 2000
        for index in range(count):
            lines.append("@pytest.fixture")
            lines.append(f"def fixture_{index:04d}(fixture_{(index + 1) % count:04d}):")
            lines.append("    return None")
            lines.append("")
        result = lint_fixture_cycles({"tests/conftest.py": "\n".join(lines)})
        self.assertEqual(len(result.cycles), 1)
        self.assertEqual(len(result.cycles[0].fixtures), count)

    def test_diamond_inside_a_cycle(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def top(bottom):
                    return bottom

                @pytest.fixture
                def bottom(top, base):
                    return top

                @pytest.fixture
                def base(top):
                    return top
                """
            )
        )
        self.assertEqual(cycle_names(result), [("base", "bottom", "top")])

    def test_cycle_with_dependents_outside(self) -> None:
        result = lint_fixture_cycles(
            conftest(
                """
                import pytest

                @pytest.fixture
                def a(b):
                    return b

                @pytest.fixture
                def b(a):
                    return a

                @pytest.fixture
                def c(a):
                    return a

                @pytest.fixture
                def d(c):
                    return c
                """
            )
        )
        self.assertEqual(result.participants, ("a", "b"))
        self.assertEqual(result.fixture_names, ("a", "b", "c", "d"))


if __name__ == "__main__":
    unittest.main()
