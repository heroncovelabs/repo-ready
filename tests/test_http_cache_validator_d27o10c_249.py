import unittest

from repo_ready.http_cache_validator_d27o10c_249 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, Public"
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

    def test_whitespace_and_quoted_values(self) -> None:
        cc = parse_cache_control('  max-age = 5 ,  s-maxage="7" ')
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, must-revalidate, max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_flag_with_qualifier_is_true(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_first_valid_delta_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=1, max-age=9").max_age, 1)

    def test_malformed_negative_and_non_integer_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, max-age"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed,
            ("max-age=-1", "s-maxage=1.5", "stale-while-revalidate=abc", "max-age"),
        )

    def test_malformed_does_not_hide_valid_repeat(self) -> None:
        cc = parse_cache_control("max-age=-5, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ("max-age=-5",))

    def test_plus_sign_and_empty_value_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=+5, s-maxage=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age=+5", "s-maxage="))

    def test_large_value_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestDeltaAndAge(unittest.TestCase):
    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"42"'), 42)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds("1e3"))
        self.assertIsNone(parse_delta_seconds("\u0663"))  # Arabic-Indic digit
        self.assertIsNone(parse_delta_seconds('"'))

    def test_parse_age_malformed_is_none(self) -> None:
        self.assertEqual(parse_age("10"), 10)
        self.assertIsNone(parse_age("-10"))
        self.assertIsNone(parse_age("ten"))
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age(""))

    def test_current_age_adds_resident_time(self) -> None:
        self.assertEqual(current_age(None, None, 100, 130), 30)

    def test_current_age_uses_larger_of_age_and_apparent_age(self) -> None:
        # apparent age 20 (date 80, received 100); Age header 50 wins.
        self.assertEqual(current_age(50, 80, 100, 100), 50)
        # Age header 5 is smaller than apparent age 20.
        self.assertEqual(current_age(5, 80, 100, 100), 20)

    def test_current_age_clamps_clock_skew(self) -> None:
        # Date in the future and now before response_time must not go negative.
        self.assertEqual(current_age(None, 200, 100, 90), 0)


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_for_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone_for_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestDecideAction(unittest.TestCase):
    def _decide(self, resp: str, *, shared: bool, age: float, req: str = "",
                freshness: int | None = None) -> str:
        response = parse_cache_control(resp)
        if freshness is None:
            freshness = freshness_lifetime(response, shared=shared)
        return decide_action(
            parse_cache_control(req),
            response,
            shared=shared,
            freshness=freshness,
            age=age,
        )

    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(self._decide("max-age=60", shared=True, age=10), STORE_FRESH)

    def test_exactly_at_lifetime_is_stale(self) -> None:
        self.assertEqual(self._decide("max-age=60", shared=True, age=60), REVALIDATE)

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(self._decide("max-age=60", shared=True, age=120), REVALIDATE)

    def test_s_maxage_override_changes_decision_for_shared_cache(self) -> None:
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(self._decide(resp, shared=True, age=50), STORE_FRESH)
        self.assertEqual(self._decide(resp, shared=False, age=50), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        self.assertEqual(
            self._decide("max-age=60, no-store", shared=False, age=0), BYPASS
        )
        self.assertEqual(
            self._decide("max-age=60, stale-while-revalidate=99, no-cache",
                         shared=True, age=61, req="no-store"),
            BYPASS,
        )
        self.assertEqual(
            self._decide("max-age=60", shared=True, age=0, req="No-Store"), BYPASS
        )

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        self.assertEqual(
            self._decide("max-age=0, stale-while-revalidate=60, no-store",
                         shared=True, age=1),
            BYPASS,
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(
            self._decide("max-age=60, private", shared=True, age=0), BYPASS
        )
        self.assertEqual(
            self._decide("max-age=60, private", shared=False, age=0), STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            self._decide("max-age=60, no-cache", shared=True, age=0), REVALIDATE
        )
        self.assertEqual(
            self._decide("max-age=60", shared=True, age=0, req="no-cache"),
            REVALIDATE,
        )

    def test_stale_while_revalidate_serves_stale(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self._decide(resp, shared=True, age=60), SERVE_STALE)
        self.assertEqual(self._decide(resp, shared=True, age=90), SERVE_STALE)
        self.assertEqual(self._decide(resp, shared=True, age=91), REVALIDATE)

    def test_stale_while_revalidate_zero_only_at_boundary(self) -> None:
        resp = "max-age=60, stale-while-revalidate=0"
        self.assertEqual(self._decide(resp, shared=False, age=60), SERVE_STALE)
        self.assertEqual(self._decide(resp, shared=False, age=61), REVALIDATE)

    def test_immutable_does_not_change_action(self) -> None:
        self.assertEqual(
            self._decide("max-age=60, immutable", shared=True, age=10), STORE_FRESH
        )

    def test_no_freshness_information_revalidates(self) -> None:
        self.assertEqual(self._decide("", shared=True, age=0), REVALIDATE)

    def test_malformed_max_age_gives_no_freshness(self) -> None:
        self.assertEqual(self._decide("max-age=-1", shared=True, age=0), REVALIDATE)
        self.assertEqual(self._decide("max-age=abc", shared=True, age=0), REVALIDATE)


if __name__ == "__main__":
    unittest.main()
