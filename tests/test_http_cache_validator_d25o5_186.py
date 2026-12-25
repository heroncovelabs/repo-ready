import unittest

from repo_ready.http_cache_validator_d25o5_186 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_header_lines_are_joined(self) -> None:
        cc = parse_cache_control(["max-age=10", "no-cache"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache)

    def test_quoted_values_and_extensions(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-A", foo=bar, baz')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.extensions, {"foo": "bar", "baz": None})

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_ages_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(
                    f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}"
                )
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(
                    cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
                )

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="60', "=, ==, max-age==5", '"\\', ",,,=,"):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_lifetime_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, age=0, shared=False).action, "revalidate")

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=-5")
        self.assertEqual(decide(cc, age=12, shared=False).action, "revalidate")


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_uses_age_header_and_resident_time(self) -> None:
        age = current_age(
            date=1000, request_time=1000, response_time=1002, now=1010, age_header="30"
        )
        # corrected_initial_age = max(2, 30 + 2) = 32; resident_time = 8.
        self.assertEqual(age, 40)

    def test_uses_apparent_age_without_age_header(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1005)
        self.assertEqual(age, 105)

    def test_invalid_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5"):
            with self.subTest(header=header):
                age = current_age(
                    date=1000, request_time=1000, response_time=1000, now=1003,
                    age_header=header,
                )
                self.assertEqual(age, 3)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertIn(decision.action, ACTIONS)

    def test_s_maxage_override_decides_freshness(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(cc, age=120, shared=True).action, "store_fresh")
        self.assertEqual(decide(cc, age=120, shared=False).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "no-store, max-age=600, s-maxage=600, stale-while-revalidate=60, "
            "immutable, public, no-cache"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(cc, age=0, shared=shared).action, "bypass")

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            age=0,
            shared=False,
            request=parse_cache_control("No-Store"),
        )
        self.assertEqual(decision.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, "bypass")
        self.assertEqual(decide(cc, age=0, shared=False).action, "store_fresh")

    def test_response_no_cache_revalidates(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600, immutable")
        self.assertEqual(decide(cc, age=0, shared=False).action, "revalidate")

    def test_request_no_cache_and_max_age_revalidate(self) -> None:
        cc = parse_cache_control("max-age=600")
        for request in ("no-cache", "max-age=5"):
            with self.subTest(request=request):
                decision = decide(
                    cc, age=10, shared=False, request=parse_cache_control(request)
                )
                self.assertEqual(decision.action, "revalidate")

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        cc = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(
            decide(cc, age=10, shared=False, request=request).action, "store_fresh"
        )
        self.assertEqual(
            decide(cc, age=700, shared=False, request=request).action, "revalidate"
        )

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide(cc, age=60, shared=False).action, "serve_stale")
        self.assertEqual(decide(cc, age=90, shared=True).action, "serve_stale")
        self.assertEqual(decide(cc, age=91, shared=False).action, "revalidate")

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        must = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(must, age=70, shared=False).action, "revalidate")
        s_maxage = parse_cache_control("s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide(s_maxage, age=70, shared=True).action, "revalidate")
        self.assertEqual(decide(s_maxage, age=10, shared=False).action, "serve_stale")

    def test_stale_without_window_revalidates(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, age=61, shared=False).action, "revalidate")

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(cc, age=75, shared=True), decide(cc, age=75, shared=True)
        )


if __name__ == "__main__":
    unittest.main()
