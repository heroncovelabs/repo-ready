import unittest

from repo_ready.http_cache_validator_d27o9b_199 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

# A response fetched instantly at t=1000 and looked up ``elapsed`` seconds later.
T0 = 1000.0


def decide_at(response_header, elapsed, **kwargs):
    return decide(
        response_header,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        **kwargs,
    )


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            'Max-Age=60, S-MAXAGE="120", No-Cache, NO-STORE, '
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=5"), CacheControl(max_age=5))


class TestMalformed(unittest.TestCase):
    def test_delta_seconds_validation(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        for bad in (None, "", "-1", "1.5", "abc", "+3", "١٢"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=x, max-age")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        self.assertEqual(decide_at("max-age=abc", 1).action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_only(self) -> None:
        cc = parse_cache_control("s-maxage=-1, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_swr_is_ignored(self) -> None:
        self.assertEqual(decide_at("max-age=10, stale-while-revalidate=-3", 12).action, REVALIDATE)

    def test_malformed_age_header_ignored(self) -> None:
        decision = decide_at("max-age=60", 5, age_header="-20")
        self.assertEqual(decision.current_age, 5)
        self.assertEqual(decision.action, STORE_FRESH)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(decide_at("max-age=60, s-maxage=600", 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_at("max-age=60, s-maxage=600", 120).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_current_age_rfc_formula(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30
        age = current_age(request_time=98, response_time=100, now=130, date=95, age=10)
        self.assertEqual(age, 42)

    def test_current_age_ignores_clock_skew(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=500), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_then_stale(self) -> None:
        fresh = decide_at("max-age=60", 59)
        self.assertEqual((fresh.action, fresh.freshness_lifetime, fresh.current_age), (STORE_FRESH, 60, 59))
        self.assertEqual(decide_at("max-age=60", 60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, stale-while-revalidate=60, no-cache, public, immutable"
        self.assertEqual(decide_at(header, 0).action, BYPASS)
        self.assertEqual(decide_at(header, 0, shared=True).action, BYPASS)
        self.assertEqual(decide_at("max-age=600", 0, request_header="No-Store").action, BYPASS)

    def test_private_shared_vs_private_cache(self) -> None:
        self.assertEqual(decide_at("private, max-age=60", 1, shared=True).action, BYPASS)
        self.assertEqual(decide_at("private, max-age=60", 1).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide_at("no-cache, max-age=600", 1).action, REVALIDATE)
        self.assertEqual(decide_at("max-age=600", 1, request_header="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_at(header, 30).action, STORE_FRESH)
        self.assertEqual(decide_at(header, 75).action, SERVE_STALE)
        self.assertEqual(decide_at(header, 90).action, REVALIDATE)

    def test_stale_while_revalidate_not_applied_with_no_cache(self) -> None:
        self.assertEqual(decide_at("no-cache, max-age=0, stale-while-revalidate=60", 1).action, REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(decide_at("max-age=600", 120, request_header="max-age=60").action, REVALIDATE)
        self.assertEqual(
            decide_at("max-age=600, immutable", 120, request_header="max-age=60").action, STORE_FRESH
        )

    def test_deterministic(self) -> None:
        first = decide_at("max-age=60, stale-while-revalidate=30", 75, shared=True)
        second = decide_at("max-age=60, stale-while-revalidate=30", 75, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
