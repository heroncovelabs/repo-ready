import unittest

from repo_ready.http_cache_validator_d24e1_392 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "public, private, no-cache, no-store, immutable, max-age=60, "
            "s-maxage=120, stale-while-revalidate=30"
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

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, No-Store, S-MaxAge=5, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertFalse(cc.no_store)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=1")
        self.assertEqual(cc, CacheControl(max_age=1))


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_recorded(self) -> None:
        for value in ("-1", "1.5", "abc", "", "10 s", '"-5"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage=x")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_directive_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("stale-while-revalidate, max-age")
        self.assertEqual(cc.invalid, ("max-age", "stale-while-revalidate"))

    def test_garbage_does_not_raise(self) -> None:
        for header in ('"', '=,=,"', 'private="unterminated, max-age=5', "\x00;;", "max-age=="):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_huge_value_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertIsNone(parse_delta_seconds(-3))
        self.assertIsNone(parse_delta_seconds(True))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("+5"))

    def test_malformed_max_age_revalidates(self) -> None:
        decision = decide("max-age=-10, stale-while-revalidate=60", shared=False, age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_revalidates_shared(self) -> None:
        decision = decide("max-age=60, s-maxage=1.5", shared=True, age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 60)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=2000, date=1000), 5)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1002, now=1010, age="5")
        # corrected_initial_age = max(2, 5 + 2) = 7; resident_time = 8
        self.assertEqual(age, 15)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1001, now=1001)
        self.assertEqual(age, 101)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for bad in ("-4", "1.5", "soon"):
            with self.subTest(age=bad):
                self.assertEqual(
                    current_age(date=1000, request_time=1000, response_time=1000, now=1003, age=bad),
                    3,
                )


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", shared=False, age=60).action, CacheAction.REVALIDATE)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, shared=True, age=50).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age=50).action, CacheAction.REVALIDATE)

    def test_no_store_precedence(self) -> None:
        for header in (
            "no-store, max-age=600, immutable",
            "NO-STORE, no-cache, stale-while-revalidate=60",
            "max-age=-1, no-store",
        ):
            with self.subTest(header=header):
                for shared in (True, False):
                    self.assertEqual(
                        decide(header, shared=shared, age=0).action, CacheAction.BYPASS
                    )

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", "no-store", shared=False, age=0)
        self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, age=0).action, CacheAction.BYPASS)
        self.assertEqual(
            decide("private, max-age=60", shared=False, age=0).action, CacheAction.STORE_FRESH
        )

    def test_public_response_in_shared_cache(self) -> None:
        self.assertEqual(decide("public, max-age=60", shared=True, age=0).action, CacheAction.STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", shared=False, age=0).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=True, age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, shared=True, age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, shared=True, age=89).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, shared=True, age=90).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=True, age=70).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=70).action, CacheAction.REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", "No-Cache", shared=False, age=0).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", shared=False, age=31).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", shared=False, age=30).action, CacheAction.STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, "no-cache", shared=True, age=10).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, "no-cache", shared=True, age=600).action, CacheAction.REVALIDATE)

    def test_accepts_parsed_cache_control_and_is_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, None, shared=True, age=5), decide("max-age=60", shared=True, age=5))

    def test_missing_header_revalidates(self) -> None:
        self.assertEqual(decide(None, shared=False, age=0).action, CacheAction.REVALIDATE)

    def test_action_values(self) -> None:
        self.assertEqual(
            [action.value for action in CacheAction],
            ["store_fresh", "revalidate", "serve_stale", "bypass"],
        )


if __name__ == "__main__":
    unittest.main()
