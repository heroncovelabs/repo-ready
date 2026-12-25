import unittest

from repo_ready import http_cache_validator_d25o1_115 as cache
from repo_ready.http_cache_validator_d25o1_115 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
)


def decide(header, age=0, shared=False, **kwargs):
    return decide_cache_action(
        header, shared=shared, response_time=1000, now=1000 + age, **kwargs
    )


class TestParse(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cache.__all__:
            self.assertTrue(hasattr(cache, name), name)

    def test_all_directives_case_insensitive(self) -> None:
        parsed = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=30, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=10, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(
            parsed,
            CacheControl(
                max_age=60,
                s_maxage=30,
                stale_while_revalidate=10,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_unknown_and_multiple_lines(self) -> None:
        for header in (None, "", " , ,", "community=x", []):
            self.assertEqual(parse_cache_control(header), CacheControl())
        parsed = parse_cache_control(["max-age=5", "public, max-age=9"])
        self.assertEqual(parsed, CacheControl(max_age=5, public=True))

    def test_quoted_arguments(self) -> None:
        parsed = parse_cache_control('private="a, no-store", max-age="7"')
        self.assertEqual(parsed, CacheControl(private=True, max_age=7))

    def test_unterminated_quote_keeps_later_directives(self) -> None:
        self.assertTrue(parse_cache_control('x="abc, no-store').no_store)

    def test_malformed_ages_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+3", "1e3", '"', "\u0663"):
            with self.subTest(value=value):
                parsed = parse_cache_control(f"max-age={value}, public")
                self.assertIsNone(parsed.max_age)
                self.assertEqual(parsed.invalid, ("max-age",))
                self.assertTrue(parsed.public)

    def test_missing_argument_and_each_age_directive(self) -> None:
        parsed = parse_cache_control("max-age, s-maxage=-5, stale-while-revalidate=x")
        self.assertEqual(
            parsed.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_huge_values_are_capped(self) -> None:
        parsed = parse_cache_control("max-age=" + "9" * 6000)
        self.assertEqual(parsed.max_age, MAX_DELTA_SECONDS)

    def test_wrong_types(self) -> None:
        for header in (5, [b"no-store"]):
            with self.assertRaises(TypeError):
                parse_cache_control(header)


class TestAgeAndLifetime(unittest.TestCase):
    def test_current_age_uses_corrected_age(self) -> None:
        age = compute_current_age(
            request_time=98, response_time=100, date_value=95, age_header="10", now=130
        )
        self.assertEqual(age, 42)

    def test_current_age_uses_apparent_age(self) -> None:
        age = compute_current_age(response_time=100, date_value=50, now=110)
        self.assertEqual(age, 60)

    def test_clock_skew_counts_as_zero(self) -> None:
        age = compute_current_age(
            request_time=200, response_time=100, date_value=300, now=50
        )
        self.assertEqual(age, 0)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-4", "x", "1.5", -4, 1.5):
            with self.subTest(header=header):
                age = compute_current_age(response_time=0, now=3, age_header=header)
                self.assertEqual(age, 3)

    def test_invalid_times(self) -> None:
        with self.assertRaises(TypeError):
            compute_current_age(response_time="0", now=1)
        with self.assertRaises(ValueError):
            compute_current_age(response_time=0, now=float("nan"))
        with self.assertRaises(TypeError):
            compute_current_age(response_time=0, now=1, age_header=True)

    def test_lifetime_precedence(self) -> None:
        both = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(compute_freshness_lifetime(both, shared=True), 600)
        self.assertEqual(compute_freshness_lifetime(both, shared=False), 60)

    def test_expires_fallback(self) -> None:
        empty = CacheControl()
        self.assertEqual(
            compute_freshness_lifetime(empty, shared=False, expires=150, date_value=100),
            50,
        )
        self.assertEqual(compute_freshness_lifetime(empty, shared=False), 0)

    def test_invalid_freshness_is_stale(self) -> None:
        for header, shared in (("max-age=-1", False), ("s-maxage=x, max-age=9", True)):
            parsed = parse_cache_control(header)
            lifetime = compute_freshness_lifetime(
                parsed, shared=shared, expires=500, date_value=0
            )
            self.assertEqual(lifetime, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_and_stale_boundary(self) -> None:
        self.assertEqual(decide("max-age=60", 59).action, STORE_FRESH)
        self.assertEqual(decide("max-age=60", 60).action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        shared = decide(header, 50, shared=True)
        self.assertEqual((shared.action, shared.freshness_lifetime), (STORE_FRESH, 100))
        self.assertEqual(shared.current_age, 50)
        self.assertEqual(decide(header, 50).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        header = "public, immutable, no-cache, max-age=60, no-store"
        self.assertEqual(decide(header).action, BYPASS)
        request = decide("max-age=60", request_cache_control="No-Store, no-cache")
        self.assertEqual(request.action, BYPASS)

    def test_private_and_authorization(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60").action, STORE_FRESH)
        denied = decide("max-age=60", shared=True, has_authorization=True)
        self.assertEqual(denied.action, BYPASS)
        allowed = decide("public, max-age=60", shared=True, has_authorization=True)
        self.assertEqual(allowed.action, STORE_FRESH)

    def test_no_cache(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60").action, REVALIDATE)
        request = decide("max-age=60", request_cache_control="no-cache")
        self.assertEqual(request.action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        reload = {"request_cache_control": "max-age=0"}
        self.assertEqual(decide("max-age=60", 5, **reload).action, REVALIDATE)
        immutable = "max-age=60, immutable"
        self.assertEqual(decide(immutable, 5, **reload).action, STORE_FRESH)
        self.assertEqual(decide(immutable, 60, **reload).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 60).action, SERVE_STALE)
        self.assertEqual(decide(header, 90).action, SERVE_STALE)
        self.assertEqual(decide(header, 91).action, REVALIDATE)
        zero = "max-age=60, stale-while-revalidate=0"
        self.assertEqual(decide(zero, 60).action, REVALIDATE)

    def test_stale_serving_prohibited(self) -> None:
        swr = "stale-while-revalidate=30"
        self.assertEqual(
            decide(f"max-age=1, must-revalidate, {swr}", 5).action, REVALIDATE
        )
        for directive in ("max-age=1, proxy-revalidate", "s-maxage=1"):
            header = f"{directive}, {swr}"
            self.assertEqual(decide(header, 5, shared=True).action, REVALIDATE)
        private = decide(f"max-age=1, proxy-revalidate, {swr}", 5)
        self.assertEqual(private.action, SERVE_STALE)

    def test_malformed_headers_do_not_crash(self) -> None:
        for header in ("max-age=-5", "max-age=abc", ',,=,="', "max-age==3"):
            with self.subTest(header=header):
                self.assertEqual(decide(header).action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
