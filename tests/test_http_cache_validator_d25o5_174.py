import unittest

from repo_ready import http_cache_validator_d25o5_174 as cv
from repo_ready.http_cache_validator_d25o5_174 import (
    ACTIONS,
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

NO_DIRECTIVES = CacheControl()


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cv.__all__:
            self.assertTrue(hasattr(cv, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(""), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(" , ,"), NO_DIRECTIVES)

    def test_case_insensitive_names(self) -> None:
        parsed = parse_cache_control("MAX-Age=60, No-Store, PUBLIC")
        self.assertEqual(parsed.max_age, 60)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.public)
        self.assertEqual(parsed.malformed, ())

    def test_all_flags(self) -> None:
        parsed = parse_cache_control(
            "no-cache, no-transform, only-if-cached, must-revalidate, proxy-revalidate, immutable, private"
        )
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.no_transform)
        self.assertTrue(parsed.only_if_cached)
        self.assertTrue(parsed.must_revalidate)
        self.assertTrue(parsed.proxy_revalidate)
        self.assertTrue(parsed.immutable)
        self.assertTrue(parsed.private)
        self.assertFalse(parsed.public)

    def test_immutable_case_insensitive(self) -> None:
        parsed = parse_cache_control("Max-Age=31536000, IMMUTABLE")
        self.assertTrue(parsed.immutable)
        self.assertEqual(parsed.max_age, 31536000)
        self.assertEqual(parsed.malformed, ())

    def test_delta_directives(self) -> None:
        parsed = parse_cache_control("s-maxage=10, stale-while-revalidate=30, stale-if-error=5")
        self.assertEqual(parsed.s_maxage, 10)
        self.assertEqual(parsed.stale_while_revalidate, 30)
        self.assertEqual(parsed.stale_if_error, 5)
        self.assertIsNone(parsed.max_age)

    def test_zero_is_a_valid_delta(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_quoted_field_list_is_accepted(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, Age", no-cache="Vary"')
        self.assertTrue(parsed.private)
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        parsed = parse_cache_control("community=\"UCI\", max-age=5, foo")
        self.assertEqual(parsed.max_age, 5)
        self.assertEqual(parsed.malformed, ())

    def test_malformed_negative_delta_is_recorded(self) -> None:
        parsed = parse_cache_control("max-age=-1, s-maxage=10")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.s_maxage, 10)
        self.assertEqual(parsed.malformed, ("max-age=-1",))

    def test_malformed_non_integer_delta(self) -> None:
        for value in ["1.5", "abc", "", "+3", "1e3", "0x10"]:
            with self.subTest(value=value):
                parsed = parse_cache_control(f"max-age={value}")
                self.assertIsNone(parsed.max_age)
                self.assertEqual(len(parsed.malformed), 1)

    def test_delta_without_value_is_malformed(self) -> None:
        parsed = parse_cache_control("max-age")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.malformed, ("max-age",))

    def test_flag_with_value_is_malformed(self) -> None:
        parsed = parse_cache_control("no-store=1")
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.malformed, ("no-store=1",))

    def test_unquoted_field_list_is_malformed(self) -> None:
        parsed = parse_cache_control("no-cache=Vary")
        self.assertFalse(parsed.no_cache)
        self.assertEqual(parsed.malformed, ("no-cache=Vary",))

    def test_conflicting_duplicates_are_malformed(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.malformed, ("max-age=20",))

    def test_identical_duplicates_are_fine(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.malformed, ())

    def test_bad_token_is_malformed(self) -> None:
        parsed = parse_cache_control("bad name=1, max-age=4")
        self.assertEqual(parsed.max_age, 4)
        self.assertEqual(parsed.malformed, ("bad name=1",))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("120"), 120)
        self.assertEqual(parse_age(" 0 "), 0)

    def test_absent(self) -> None:
        self.assertIsNone(parse_age(None))

    def test_malformed_is_ignored(self) -> None:
        for value in ["-5", "1.0", "", "ten", "+2"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(12)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_prefers_s_maxage(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_private_ignores_s_maxage_alone(self) -> None:
        response = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(freshness_lifetime(response, shared=True), 600)

    def test_no_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=True), 0)

    def test_zero_s_maxage_overrides_max_age_for_shared(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime("max-age=5", shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_age_header_adds_to_age(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130, age=50), 80)

    def test_response_delay_counts(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=103, now=110, age=0), 10)

    def test_apparent_age_from_date(self) -> None:
        # Date is 20s before the response arrived, so apparent age 20 beats age 5.
        self.assertEqual(
            current_age(request_time=100, response_time=100, now=100, age=5, date=80), 20
        )

    def test_invalid_order_raises(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=10, response_time=5, now=20)
        with self.assertRaises(ValueError):
            current_age(request_time=10, response_time=20, now=15)

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=1, age=-1)


class TestDecideCacheAction(unittest.TestCase):
    def decide(self, request: str, response: str, *, shared: bool, age: int):
        return decide_cache_action(
            parse_cache_control(request), parse_cache_control(response), shared=shared, age=age
        )

    def test_fresh_is_store_fresh(self) -> None:
        decision = self.decide("", "max-age=60", shared=True, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age, decision.stale_by), (60, 10, 0))

    def test_boundary_age_equal_to_lifetime_is_stale(self) -> None:
        decision = self.decide("", "max-age=60", shared=True, age=60)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.stale_by, 0)

    def test_stale_without_swr_revalidates(self) -> None:
        decision = self.decide("", "max-age=60", shared=True, age=90)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.stale_by, 30)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(self.decide("", response, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(self.decide("", response, shared=False, age=50).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(self.decide("", "no-store, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(self.decide("no-store", "max-age=60", shared=False, age=0).action, BYPASS)
        self.assertEqual(self.decide("no-store", "no-cache, max-age=60", shared=True, age=0).action, BYPASS)

    def test_private_bypasses_shared_only(self) -> None:
        self.assertEqual(self.decide("", "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(self.decide("", "private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidate(self) -> None:
        self.assertEqual(self.decide("", "no-cache, max-age=60", shared=True, age=0).action, REVALIDATE)
        self.assertEqual(self.decide("no-cache", "max-age=60", shared=True, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        decision = self.decide("", response, shared=True, age=80)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual(decision.stale_by, 20)

    def test_stale_while_revalidate_boundary(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self.decide("", response, shared=True, age=90).action, SERVE_STALE)
        self.assertEqual(self.decide("", response, shared=True, age=91).action, REVALIDATE)

    def test_must_revalidate_blocks_swr(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(self.decide("", response, shared=False, age=70).action, REVALIDATE)

    def test_proxy_revalidate_blocks_swr_for_shared_only(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(self.decide("", response, shared=True, age=70).action, REVALIDATE)
        self.assertEqual(self.decide("", response, shared=False, age=70).action, SERVE_STALE)

    def test_only_if_cached_bypasses_stale(self) -> None:
        self.assertEqual(self.decide("only-if-cached", "max-age=60", shared=True, age=90).action, BYPASS)
        self.assertEqual(self.decide("only-if-cached", "max-age=60", shared=True, age=10).action, STORE_FRESH)

    def test_malformed_age_directive_is_not_a_lifetime(self) -> None:
        decision = self.decide("", "max-age=-5", shared=True, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.decide("", "max-age=60", shared=True, age=-1)

    def test_wrong_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            decide_cache_action("max-age=1", NO_DIRECTIVES, shared=True, age=0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
