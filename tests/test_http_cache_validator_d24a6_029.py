import unittest

from repo_ready.http_cache_validator_d24a6_029 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_all_supported_directives(self) -> None:
        cc = parse_cache_control(
            'max-age=1, s-maxage=2, stale-while-revalidate=3, must-revalidate, '
            "immutable, private, public"
        )
        self.assertEqual(
            (cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (1, 2, 3)
        )
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_quoted_age_value_and_quoted_private_field(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Foo"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_valid_age_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=9").max_age, 5)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_age_is_ignored_and_recorded(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=-5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_non_integer_age_is_ignored(self) -> None:
        for value in ("1.5", "abc", "1e3", "+5", "", "0x10"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_age_without_value_is_invalid(self) -> None:
        cc = parse_cache_control("max-age, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "stale-while-revalidate"))

    def test_invalid_duplicate_does_not_replace_valid_value(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=-3")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_unknown_directives_and_stray_tokens_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, ;;, =5, extension")
        self.assertEqual(cc, CacheControl())

    def test_huge_integer_still_parses(self) -> None:
        cc = parse_cache_control("max-age=" + "9" * 30)
        self.assertEqual(cc.max_age, int("9" * 30))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        resp = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(resp, shared=True), 600)
        self.assertEqual(freshness_lifetime(resp, shared=False), 60)

    def test_max_age_used_when_no_s_maxage(self) -> None:
        resp = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(resp, shared=True), 60)

    def test_no_lifetime_directives_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_without_age_header(self) -> None:
        self.assertEqual(
            compute_current_age(None, stored_at=100.0, now=130.9), 30
        )

    def test_current_age_adds_initial_age(self) -> None:
        self.assertEqual(
            compute_current_age("20", stored_at=100.0, now=110.0), 30
        )

    def test_current_age_ignores_malformed_age_header(self) -> None:
        for value in ("-4", "soon", "2.5"):
            with self.subTest(value=value):
                self.assertEqual(
                    compute_current_age(value, stored_at=0.0, now=5.0), 5
                )

    def test_clock_skew_clamps_resident_time(self) -> None:
        self.assertEqual(compute_current_age(None, stored_at=50.0, now=10.0), 0)


class TestDecisions(unittest.TestCase):
    def _decide(self, req: str, resp: str, age: int, shared: bool = True) -> str:
        return decide_cache_action(
            parse_cache_control(req),
            parse_cache_control(resp),
            current_age=age,
            shared=shared,
        )

    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(self._decide("", "max-age=60", 59), STORE_FRESH)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(self._decide("", "max-age=60", 60), REVALIDATE)

    def test_s_maxage_overrides_max_age_in_decision(self) -> None:
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(self._decide("", resp, 50, shared=True), STORE_FRESH)
        self.assertEqual(self._decide("", resp, 50, shared=False), REVALIDATE)

    def test_request_max_age_lowers_lifetime(self) -> None:
        self.assertEqual(self._decide("max-age=5", "max-age=60", 10), REVALIDATE)
        self.assertEqual(self._decide("max-age=0", "max-age=60", 0), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        self.assertEqual(
            self._decide("no-store", "max-age=60, no-cache", 0), BYPASS
        )
        self.assertEqual(
            self._decide("max-age=60", "no-store, stale-while-revalidate=99", 61),
            BYPASS,
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(self._decide("", "private, max-age=60", 1, shared=True), BYPASS)
        self.assertEqual(
            self._decide("", "private, max-age=60", 1, shared=False), STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self._decide("no-cache", "max-age=60", 0), REVALIDATE)
        self.assertEqual(self._decide("", "no-cache, max-age=60", 0), REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self._decide("", resp, 60), SERVE_STALE)
        self.assertEqual(self._decide("", resp, 90), SERVE_STALE)
        self.assertEqual(self._decide("", resp, 91), REVALIDATE)

    def test_stale_while_revalidate_ignored_with_must_revalidate(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(self._decide("", resp, 70), REVALIDATE)

    def test_no_freshness_info_revalidates(self) -> None:
        self.assertEqual(self._decide("", "", 0), REVALIDATE)

    def test_negative_age_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self._decide("", "max-age=60", -1)


if __name__ == "__main__":
    unittest.main()
