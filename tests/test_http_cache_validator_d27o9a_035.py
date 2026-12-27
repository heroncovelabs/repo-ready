import unittest

from repo_ready import http_cache_validator_d27o9a_035 as cv
from repo_ready.http_cache_validator_d27o9a_035 import (
    ACTIONS,
    MAX_DELTA,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        parsed = parse_cache_control("MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Private")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 120)
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.private)
        self.assertFalse(parsed.public)

    def test_all_named_directives(self) -> None:
        parsed = parse_cache_control(
            "public, immutable, must-revalidate, proxy-revalidate, stale-while-revalidate=30, stale-if-error=5"
        )
        self.assertTrue(parsed.public)
        self.assertTrue(parsed.immutable)
        self.assertTrue(parsed.must_revalidate)
        self.assertTrue(parsed.proxy_revalidate)
        self.assertEqual(parsed.stale_while_revalidate, 30)
        self.assertEqual(parsed.stale_if_error, 5)
        self.assertEqual(parsed.invalid, ())

    def test_quoted_delta_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_unknown_directive_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom, foo=bar"), CacheControl())

    def test_clamped_to_max_delta(self) -> None:
        self.assertEqual(parse_cache_control(f"max-age={MAX_DELTA + 10}").max_age, MAX_DELTA)

    def test_malformed_delta_is_ignored_and_recorded(self) -> None:
        for header in ["max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=+3"]:
            with self.subTest(header=header):
                parsed = parse_cache_control(header)
                self.assertIsNone(parsed.max_age)
                self.assertEqual(parsed.invalid, ("max-age",))

    def test_malformed_does_not_break_other_directives(self) -> None:
        parsed = parse_cache_control("max-age=-5, no-store, s-maxage=10")
        self.assertIsNone(parsed.max_age)
        self.assertTrue(parsed.no_store)
        self.assertEqual(parsed.s_maxage, 10)
        self.assertEqual(parsed.invalid, ("max-age",))

    def test_conflicting_duplicate_is_invalid(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.invalid, ("max-age",))

    def test_identical_duplicate_is_accepted(self) -> None:
        parsed = parse_cache_control("max-age=10, MAX-AGE=10")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.invalid, ())

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        for bad in ["-3", "2.5", "", "ten"]:
            with self.subTest(bad=bad):
                self.assertIsNone(parse_age(bad))
        with self.assertRaises(TypeError):
            parse_age(7)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response), 60)

    def test_private_cache_ignores_s_maxage(self) -> None:
        response = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(response), 0)

    def test_no_directives_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_fresh_arrival_with_no_age_header(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)

    def test_resident_time_adds_up(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1002, now=1010)
        # apparent age 2, response delay 2, corrected age 2, resident time 8
        self.assertEqual(age, 10)

    def test_age_header_used_when_larger(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1000, now=1000, age=50)
        self.assertEqual(age, 50)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1005)
        self.assertEqual(age, 5)

    def test_invalid_ordering_raises(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=5, response_time=4, now=10)
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=0, response_time=11, now=10)

    def test_negative_or_non_integer_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date=-1, request_time=0, response_time=0, now=0)
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=0, response_time=0, now=0, age=-2)
        with self.assertRaises(TypeError):
            current_age(date=0.5, request_time=0, response_time=0, now=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(date=0, request_time=0, response_time=0, now=True)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))

    def test_fresh_within_lifetime(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=59)
        self.assertEqual((decision.action, decision.reason), ("store_fresh", "fresh"))

    def test_stale_at_boundary_without_window(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60"), age=60).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("max-age=600, no-store")
        self.assertEqual(decide(response).action, "bypass")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(parse_cache_control("max-age=600"), request).action, "bypass")
        self.assertEqual(decide(response, request, shared=True, age=0).reason, "no-store")

    def test_private_bypassed_only_by_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, private")
        self.assertEqual(decide(response, shared=True).action, "bypass")
        self.assertEqual(decide(response, age=1).action, "store_fresh")

    def test_s_maxage_drives_shared_decision(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(response, shared=True, age=50).action, "store_fresh")
        self.assertEqual(decide(response, age=50).action, "revalidate")

    def test_no_cache_forces_revalidate(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60, no-cache"), age=0).action, "revalidate")
        self.assertEqual(
            decide(parse_cache_control("max-age=60"), parse_cache_control("no-cache"), age=0).action,
            "revalidate",
        )

    def test_request_max_age_forces_revalidate(self) -> None:
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(response, parse_cache_control("max-age=30"), age=31).action, "revalidate")
        self.assertEqual(decide(response, parse_cache_control("max-age=30"), age=30).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=60).action, "serve_stale")
        self.assertEqual(decide(response, age=89).action, "serve_stale")
        decision = decide(response, age=90)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "stale"))

    def test_must_revalidate_disables_stale_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=70).action, "revalidate")

    def test_proxy_revalidate_only_for_shared(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, age=70, shared=True).action, "revalidate")
        self.assertEqual(decide(response, age=70).action, "serve_stale")

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), age=-1)

    def test_module_has_no_unexpected_exports(self) -> None:
        for name in cv.__all__:
            self.assertTrue(hasattr(cv, name), name)


if __name__ == "__main__":
    unittest.main()
