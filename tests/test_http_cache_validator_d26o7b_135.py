import unittest

from repo_ready import http_cache_validator_d26o7b_135 as cv
from repo_ready.http_cache_validator_d26o7b_135 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parseAge,
    parseCacheControl,
)

NONE = CacheControl()


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cv.__all__:
            self.assertTrue(hasattr(cv, name), name)

    def test_snake_case_aliases(self) -> None:
        self.assertIs(cv.parse_cache_control, parseCacheControl)
        self.assertIs(cv.parse_age, parseAge)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseDirectives(unittest.TestCase):
    def test_none_and_blank(self) -> None:
        self.assertEqual(parseCacheControl(None), NONE)
        self.assertEqual(parseCacheControl(""), NONE)
        self.assertEqual(parseCacheControl(" , ,"), NONE)

    def test_delta_seconds(self) -> None:
        parsed = parseCacheControl("max-age=60, s-maxage=120, stale-while-revalidate=30")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 120)
        self.assertEqual(parsed.stale_while_revalidate, 30)
        self.assertEqual(parsed.invalid, ())

    def test_case_insensitive_names(self) -> None:
        parsed = parseCacheControl("MAX-AGE=5, No-Store, PUBLIC, Immutable")
        self.assertEqual(parsed.max_age, 5)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.public)
        self.assertTrue(parsed.immutable)

    def test_flags(self) -> None:
        parsed = parseCacheControl("must-revalidate, proxy-revalidate, no-transform, only-if-cached")
        self.assertTrue(parsed.must_revalidate)
        self.assertTrue(parsed.proxy_revalidate)
        self.assertTrue(parsed.no_transform)
        self.assertTrue(parsed.only_if_cached)

    def test_private_and_no_cache_bare(self) -> None:
        parsed = parseCacheControl("private, no-cache")
        self.assertTrue(parsed.private)
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.private_fields, ())
        self.assertEqual(parsed.no_cache_fields, ())

    def test_field_qualified_forms(self) -> None:
        parsed = parseCacheControl('no-cache="Set-Cookie, X-Token", private="Authorization"')
        self.assertFalse(parsed.no_cache)
        self.assertEqual(parsed.no_cache_fields, ("set-cookie", "x-token"))
        self.assertFalse(parsed.private)
        self.assertEqual(parsed.private_fields, ("authorization",))

    def test_unknown_directives_ignored(self) -> None:
        parsed = parseCacheControl("community=\"UCI\", max-age=10")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parseCacheControl("max-age=10, max-age=99").max_age, 10)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_delta_is_invalid(self) -> None:
        parsed = parseCacheControl("max-age=-1")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.invalid, ("max-age=-1",))

    def test_fractional_and_signed_delta_invalid(self) -> None:
        for value in ["1.5", "+3", "1e3", "0x10", "abc", ""]:
            with self.subTest(value=value):
                parsed = parseCacheControl(f"s-maxage={value}")
                self.assertIsNone(parsed.s_maxage)
                self.assertEqual(len(parsed.invalid), 1)

    def test_missing_argument_is_invalid(self) -> None:
        parsed = parseCacheControl("max-age, stale-while-revalidate")
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.stale_while_revalidate)
        self.assertEqual(parsed.invalid, ("max-age", "stale-while-revalidate"))

    def test_quoted_delta_is_invalid(self) -> None:
        parsed = parseCacheControl('max-age="60"')
        self.assertIsNone(parsed.max_age)
        self.assertEqual(len(parsed.invalid), 1)

    def test_flag_with_argument_is_invalid(self) -> None:
        parsed = parseCacheControl("no-store=1")
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.invalid, ("no-store=1",))

    def test_unterminated_field_list_is_invalid(self) -> None:
        parsed = parseCacheControl('no-cache="abc')
        self.assertFalse(parsed.no_cache)
        self.assertEqual(len(parsed.invalid), 1)

    def test_empty_directive_name_is_invalid(self) -> None:
        parsed = parseCacheControl("=5, max-age=7")
        self.assertEqual(parsed.max_age, 7)
        self.assertEqual(parsed.invalid, ("=5",))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(10)  # type: ignore[arg-type]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parseAge("0"), 0)
        self.assertEqual(parseAge(" 42 "), 42)

    def test_malformed_returns_none(self) -> None:
        for value in [None, "", "-1", "1.5", "+2", "ten", "3 4", 5]:
            with self.subTest(value=value):
                self.assertIsNone(parseAge(value))  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        response = parseCacheControl("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_alone_for_private_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parseCacheControl("s-maxage=600"), shared=False), 0)

    def test_zero_when_absent(self) -> None:
        self.assertEqual(freshness_lifetime(NONE, shared=True), 0)

    def test_zero_max_age_is_valid(self) -> None:
        self.assertEqual(freshness_lifetime(parseCacheControl("max-age=0"), shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_simple_resident_age(self) -> None:
        # Date 100, request 100, response 100, no Age, now 130 -> 30s old.
        self.assertEqual(
            current_age(date_value=100, request_time=100, response_time=100, age_value=0, now=130),
            30,
        )

    def test_age_header_counts(self) -> None:
        # Age header 50 with no delay: corrected initial age 50, plus 10 resident.
        self.assertEqual(
            current_age(date_value=100, request_time=100, response_time=100, age_value=50, now=110),
            60,
        )

    def test_apparent_age_used_when_larger(self) -> None:
        # Date is 20s before response: apparent age 20 beats Age 5.
        self.assertEqual(
            current_age(date_value=80, request_time=100, response_time=100, age_value=5, now=100),
            20,
        )

    def test_response_delay_added_to_age(self) -> None:
        # Request at 100, response at 104: delay 4 added to Age 3 -> 7 initial.
        self.assertEqual(
            current_age(date_value=104, request_time=100, response_time=104, age_value=3, now=104),
            7,
        )

    def test_clock_order_violations(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=10, response_time=5, age_value=0, now=20)
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=0, response_time=30, age_value=0, now=20)

    def test_negative_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=0, response_time=0, age_value=-1, now=0)

    def test_non_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            current_age(date_value=0.5, request_time=0, response_time=0, age_value=0, now=0)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        result = decide(NONE, parseCacheControl("max-age=60"), shared=False, age=59)
        self.assertEqual((result.action, result.current_age, result.freshness_lifetime), ("store_fresh", 59, 60))

    def test_exactly_expired_is_not_fresh(self) -> None:
        result = decide(NONE, parseCacheControl("max-age=60"), shared=False, age=60)
        self.assertEqual(result.action, "revalidate")

    def test_s_maxage_governs_shared_cache(self) -> None:
        response = parseCacheControl("max-age=10, s-maxage=100")
        self.assertEqual(decide(NONE, response, shared=True, age=50).action, "store_fresh")
        self.assertEqual(decide(NONE, response, shared=False, age=50).action, "revalidate")

    def test_no_store_precedence_request(self) -> None:
        result = decide(parseCacheControl("no-store"), parseCacheControl("max-age=60"), shared=False, age=0)
        self.assertEqual((result.action, result.reason), ("bypass", "no-store"))

    def test_no_store_precedence_over_freshness_and_stale(self) -> None:
        response = parseCacheControl("max-age=60, no-store, stale-while-revalidate=100")
        self.assertEqual(decide(NONE, response, shared=False, age=1).action, "bypass")
        self.assertEqual(decide(NONE, response, shared=False, age=61).action, "bypass")

    def test_private_bypassed_by_shared_only(self) -> None:
        response = parseCacheControl("private, max-age=60")
        self.assertEqual(decide(NONE, response, shared=True, age=0).action, "bypass")
        self.assertEqual(decide(NONE, response, shared=False, age=0).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NONE, response, shared=False, age=75).action, "serve_stale")
        self.assertEqual(decide(NONE, response, shared=False, age=90).action, "serve_stale")

    def test_stale_while_revalidate_window_expires(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30")
        result = decide(NONE, response, shared=False, age=91)
        self.assertEqual((result.action, result.reason), ("revalidate", "stale"))

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(NONE, response, shared=False, age=70).action, "revalidate")

    def test_proxy_revalidate_only_for_shared(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(NONE, response, shared=True, age=70).action, "revalidate")
        self.assertEqual(decide(NONE, response, shared=False, age=70).action, "serve_stale")

    def test_no_cache_forces_revalidate(self) -> None:
        self.assertEqual(
            decide(NONE, parseCacheControl("max-age=60, no-cache"), shared=False, age=0).action,
            "revalidate",
        )
        self.assertEqual(
            decide(parseCacheControl("no-cache"), parseCacheControl("max-age=60"), shared=False, age=0).action,
            "revalidate",
        )

    def test_field_qualified_no_cache_forces_revalidate(self) -> None:
        response = parseCacheControl('max-age=60, no-cache="Set-Cookie"')
        self.assertEqual(decide(NONE, response, shared=False, age=0).action, "revalidate")

    def test_zero_max_age_always_stale(self) -> None:
        result = decide(NONE, parseCacheControl("max-age=0"), shared=False, age=0)
        self.assertEqual(result.action, "revalidate")

    def test_no_directives_means_revalidate(self) -> None:
        result = decide(NONE, NONE, shared=True, age=0)
        self.assertEqual((result.action, result.freshness_lifetime), ("revalidate", 0))

    def test_malformed_max_age_is_ignored_in_decision(self) -> None:
        result = decide(NONE, parseCacheControl("max-age=-5"), shared=False, age=0)
        self.assertEqual(result.action, "revalidate")

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decide(None, NONE, shared=False, age=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(NONE, NONE, shared=1, age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(NONE, NONE, shared=False, age=-1)


if __name__ == "__main__":
    unittest.main()
