import unittest

from repo_ready import http_cache_validator_d24a6_065 as m
from repo_ready.http_cache_validator_d24a6_065 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_module_exports(self) -> None:
        for name in m.__all__:
            self.assertTrue(hasattr(m, name), name)

    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("bypass", "store_fresh", "serve_stale", "revalidate"))

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        control = parse_cache_control("MAX-Age=60, No-Cache, PRIVATE, Immutable")
        self.assertEqual(control.max_age, 60)
        self.assertTrue(control.no_cache)
        self.assertTrue(control.private)
        self.assertTrue(control.immutable)
        self.assertFalse(control.public)

    def test_all_flags(self) -> None:
        control = parse_cache_control(
            "no-store, no-transform, only-if-cached, must-revalidate, proxy-revalidate, public"
        )
        self.assertTrue(control.no_store)
        self.assertTrue(control.no_transform)
        self.assertTrue(control.only_if_cached)
        self.assertTrue(control.must_revalidate)
        self.assertTrue(control.proxy_revalidate)
        self.assertTrue(control.public)

    def test_delta_directives(self) -> None:
        control = parse_cache_control('s-maxage=30, stale-while-revalidate="10", stale-if-error=5')
        self.assertEqual(control.s_maxage, 30)
        self.assertEqual(control.stale_while_revalidate, 10)
        self.assertEqual(control.stale_if_error, 5)
        self.assertIsNone(control.max_age)

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_huge_delta_is_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, m.MAX_DELTA_SECONDS)

    def test_unknown_directives_recorded(self) -> None:
        control = parse_cache_control("foo, bar=1, max-age=5")
        self.assertEqual(control.unknown, ("foo", "bar"))
        self.assertEqual(control.max_age, 5)

    def test_malformed_negative_delta(self) -> None:
        control = parse_cache_control("max-age=-5")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.malformed, ("max-age",))

    def test_malformed_non_integer_delta(self) -> None:
        control = parse_cache_control("max-age=1.5, s-maxage=abc, stale-while-revalidate=, stale-if-error")
        self.assertIsNone(control.max_age)
        self.assertIsNone(control.s_maxage)
        self.assertIsNone(control.stale_while_revalidate)
        self.assertIsNone(control.stale_if_error)
        self.assertEqual(control.malformed, ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"))

    def test_malformed_does_not_block_later_valid_value(self) -> None:
        control = parse_cache_control("max-age=x, max-age=7")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.malformed, ("max-age",))

    def test_flag_with_value_is_unknown(self) -> None:
        self.assertEqual(parse_cache_control("no-cache=x").unknown, ("no-cache",))
        self.assertFalse(parse_cache_control("no-cache=x").no_cache)

    def test_non_string_header_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(42)  # type: ignore[arg-type]

    def test_parse_age_header(self) -> None:
        self.assertIsNone(parse_age_header(None))
        self.assertEqual(parse_age_header(" 12 "), 12)
        self.assertIsNone(parse_age_header("-1"))
        self.assertIsNone(parse_age_header("soon"))
        self.assertIsNone(parse_age_header(""))
        with self.assertRaises(TypeError):
            parse_age_header(3)  # type: ignore[arg-type]


class TestFreshness(unittest.TestCase):
    def test_max_age_for_private_cache(self) -> None:
        control = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(control, shared=False), 60)

    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        control = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(control, shared=True), 300)

    def test_s_maxage_alone_only_for_shared(self) -> None:
        control = parse_cache_control("s-maxage=30")
        self.assertEqual(freshness_lifetime(control, shared=True), 30)
        self.assertEqual(freshness_lifetime(control, shared=False), 0)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_without_header(self) -> None:
        age = current_age(request_time=100, response_time=101, now=110)
        self.assertEqual(age, 10.0)

    def test_current_age_uses_date_and_age_header(self) -> None:
        # apparent age 6 (response 106 - date 100), corrected 2 + 1 = 3 -> initial 6, resident 5
        age = current_age(request_time=105, response_time=106, now=111, date=100.0, age=2)
        self.assertEqual(age, 11.0)

    def test_current_age_takes_larger_corrected_value(self) -> None:
        age = current_age(request_time=0, response_time=0, now=10, date=0, age=30)
        self.assertEqual(age, 40.0)

    def test_current_age_accepts_age_header_text(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=10, age="30"), 40.0)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        for header in ("-1", "1.5", "soon", ""):
            with self.subTest(header=header):
                self.assertEqual(current_age(request_time=0, response_time=0, now=10, age=header), 10.0)

    def test_current_age_validation(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=5, response_time=1, now=10)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=10, age=-1)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=10, age=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(request_time="0", response_time=0, now=10)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(request_time=0, response_time=0, now=True)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_within_max_age(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual((decision.action, decision.reason), ("store_fresh", "fresh"))

    def test_stale_without_swr_revalidates(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=60)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=5")
        self.assertEqual(decide(response, shared=True, age=10).action, "revalidate")
        self.assertEqual(decide(response, shared=False, age=10).action, "store_fresh")

    def test_no_store_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, stale-while-revalidate=600")
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(response, shared=shared, age=0)
                self.assertEqual(decision.action, "bypass")
                self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"), shared=False, age=0, request=parse_cache_control("no-store")
        )
        self.assertEqual(decision.action, "bypass")

    def test_private_bypasses_shared_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, shared=True, age=1).action, "bypass")
        self.assertEqual(decide(response, shared=False, age=1).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, shared=False, age=60).action, "serve_stale")
        self.assertEqual(decide(response, shared=False, age=90).action, "serve_stale")
        decision = decide(response, shared=False, age=91)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "stale"))

    def test_must_revalidate_disables_stale_serving(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, shared=False, age=61).action, "revalidate")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=60"), shared=False, age=0).action, "revalidate")

    def test_request_no_cache_forces_revalidation(self) -> None:
        decision = decide(
            parse_cache_control("max-age=60"), shared=False, age=0, request=parse_cache_control("no-cache")
        )
        self.assertEqual(decision.reason, "request no-cache")

    def test_request_max_age_exceeded(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"), shared=False, age=20, request=parse_cache_control("max-age=10")
        )
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.reason, "request max-age exceeded")

    def test_request_max_age_not_exceeded(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"), shared=False, age=5, request=parse_cache_control("max-age=10")
        )
        self.assertEqual(decision.action, "store_fresh")

    def test_malformed_max_age_is_zero_lifetime(self) -> None:
        decision = decide(parse_cache_control("max-age=-1"), shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_invalid_age_arguments(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), shared=False, age=-1)
        with self.assertRaises(TypeError):
            decide(CacheControl(), shared=False, age="1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
