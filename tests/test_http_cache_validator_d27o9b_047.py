import unittest

from repo_ready.http_cache_validator_d27o9b_047 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def decide_headers(request: str | None, response: str, *, shared: bool, age: int):
    return decide(
        parse_cache_control(request), parse_cache_control(response), shared=shared, age=age
    )


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "public, max-age=99"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_qualified_private(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.invalid, ())

    def test_whitespace_around_equals(self) -> None:
        self.assertEqual(parse_cache_control("max-age = 5").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, x-ext=foo, max-age=3")
        self.assertEqual(cc.max_age, 3)

    def test_large_values_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_parse_delta_seconds_rejects_bad_values(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", "+3", "1e3", '"', '"-2"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds("0"), 0)

    def test_malformed_age_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=abc, stale-while-revalidate=1.5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_directive_without_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age=60 junk, ==, "unterminated, no-store, =x')
        self.assertTrue(cc.no_store)
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_stale_and_revalidated(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=500, date=0), 0)
        decision = decide_headers(None, "max-age=-1", shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.reason, "malformed freshness directive")

    def test_malformed_s_maxage_only_matters_to_shared_caches(self) -> None:
        self.assertEqual(
            decide_headers(None, "max-age=60, s-maxage=x", shared=True, age=0).action,
            "revalidate",
        )
        self.assertEqual(
            decide_headers(None, "max-age=60, s-maxage=x", shared=False, age=0).action,
            "store_fresh",
        )

    def test_malformed_age_header_ignored(self) -> None:
        self.assertEqual(current_age(now=110, response_time=100, age_header="-7"), 10)
        self.assertEqual(current_age(now=110, response_time=100, age_header="abc"), 10)


class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = "max-age=60, s-maxage=600"
        self.assertEqual(decide_headers(None, response, shared=True, age=300).action, "store_fresh")
        self.assertEqual(decide_headers(None, response, shared=False, age=300).action, "revalidate")

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age_rfc_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 20 + 2, resident = 30.
        age = current_age(
            now=1032, response_time=1002, request_time=1000, date=997, age_header="20, 50"
        )
        self.assertEqual(age, 52)

    def test_current_age_ignores_clock_skew(self) -> None:
        self.assertEqual(current_age(now=100, response_time=100, date=200), 0)


class TestDecide(unittest.TestCase):
    def test_actions_constant(self) -> None:
        self.assertEqual(set(ACTIONS), {"store_fresh", "revalidate", "serve_stale", "bypass"})

    def test_fresh_response(self) -> None:
        decision = decide_headers(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide_headers(None, "max-age=60", shared=False, age=60).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, immutable, stale-while-revalidate=60, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide_headers(None, response, shared=shared, age=0).action, "bypass")
        self.assertEqual(
            decide_headers("no-store", "max-age=600", shared=False, age=0).action, "bypass"
        )
        self.assertEqual(
            decide_headers(None, "NO-CACHE, No-Store", shared=False, age=0).action, "bypass"
        )

    def test_private_response(self) -> None:
        self.assertEqual(decide_headers(None, "private, max-age=60", shared=True, age=0).action, "bypass")
        self.assertEqual(
            decide_headers(None, "private, max-age=60", shared=False, age=0).action, "store_fresh"
        )

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide_headers(None, "no-cache, max-age=60", shared=False, age=0).action, "revalidate")

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide_headers("no-cache", "max-age=60", shared=False, age=0).action, "revalidate")
        self.assertEqual(decide_headers("max-age=5", "max-age=60", shared=False, age=10).action, "revalidate")
        self.assertEqual(decide_headers("max-age=20", "max-age=60", shared=False, age=10).action, "store_fresh")

    def test_immutable_fresh_ignores_request_revalidation(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide_headers("no-cache", response, shared=False, age=10).action, "store_fresh")
        self.assertEqual(decide_headers("max-age=0", response, shared=False, age=10).action, "store_fresh")
        self.assertEqual(decide_headers("no-cache", response, shared=False, age=700).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_headers(None, response, shared=False, age=70).action, "serve_stale")
        self.assertEqual(decide_headers(None, response, shared=False, age=90).action, "serve_stale")
        self.assertEqual(decide_headers(None, response, shared=False, age=91).action, "revalidate")

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_headers("no-cache", response, shared=False, age=70).action, "revalidate")

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide_headers(None, response, shared=True, age=80).action, "serve_stale")
        self.assertEqual(decide_headers(None, response, shared=False, age=80).action, "revalidate")

    def test_decisions_are_deterministic(self) -> None:
        first = decide_headers("max-age=100", "max-age=60, swr=1", shared=True, age=5)
        second = decide_headers("max-age=100", "max-age=60, swr=1", shared=True, age=5)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
