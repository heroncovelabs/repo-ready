import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o3_035 as mod
from repo_ready.http_cache_validator_d25o3_035 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("bypass", "store_fresh", "serve_stale", "revalidate"))


class TestParseCacheControl(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_delta_seconds(self) -> None:
        parsed = parse_cache_control("max-age=60, s-maxage=120, stale-while-revalidate=30, stale-if-error=5")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 120)
        self.assertEqual(parsed.stale_while_revalidate, 30)
        self.assertEqual(parsed.stale_if_error, 5)
        self.assertEqual(parsed.malformed, ())

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_case_insensitive_names(self) -> None:
        parsed = parse_cache_control("MAX-AGE=10, No-Store, IMMUTABLE, Public")
        self.assertEqual(parsed.max_age, 10)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.immutable)
        self.assertTrue(parsed.public)

    def test_flags(self) -> None:
        parsed = parse_cache_control("no-cache, must-revalidate, proxy-revalidate, private")
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.must_revalidate)
        self.assertTrue(parsed.proxy_revalidate)
        self.assertTrue(parsed.private)
        self.assertFalse(parsed.public)

    def test_quoted_delta_seconds(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_unknown_directive_ignored(self) -> None:
        parsed = parse_cache_control("community=\"a, b\", max-age=5")
        self.assertEqual(parsed.max_age, 5)
        self.assertEqual(parsed.malformed, ())

    def test_negative_age_is_malformed_not_crash(self) -> None:
        parsed = parse_cache_control("max-age=-5, s-maxage=10")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.s_maxage, 10)
        self.assertEqual(parsed.malformed, ("max-age=-5",))

    def test_non_integer_age_is_malformed(self) -> None:
        for value in ["1.5", "abc", "", "1e3", " +4"]:
            with self.subTest(value=value):
                parsed = parse_cache_control(f"max-age={value}")
                self.assertIsNone(parsed.max_age)
                self.assertEqual(len(parsed.malformed), 1)

    def test_delta_without_value_is_malformed(self) -> None:
        parsed = parse_cache_control("max-age")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.malformed, ("max-age",))

    def test_flag_with_value_is_malformed(self) -> None:
        parsed = parse_cache_control("no-store=yes")
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.malformed, ("no-store=yes",))

    def test_duplicate_directive_is_malformed_first_wins(self) -> None:
        parsed = parse_cache_control("max-age=5, max-age=9")
        self.assertEqual(parsed.max_age, 5)
        self.assertEqual(parsed.malformed, ("max-age=9",))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("max-age=1").max_age = 2  # type: ignore[misc]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_invalid_returns_none(self) -> None:
        for value in [None, "", "-1", "2.5", "x"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(3)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_for_shared_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(response, shared=True), 120)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_none_when_absent(self) -> None:
        self.assertIsNone(freshness_lifetime(parse_cache_control("public"), shared=True))


class TestCurrentAge(unittest.TestCase):
    def test_no_date_no_age_header(self) -> None:
        age = current_age(request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30.0)

    def test_apparent_age_from_date(self) -> None:
        # Date is 20 s before the response arrived: apparent age 20, resident 30.
        age = current_age(request_time=100, response_time=100, now=130, date_value=80)
        self.assertEqual(age, 50.0)

    def test_age_header_used_when_larger(self) -> None:
        # corrected age value = 40 + delay 2 = 42 > apparent 0.
        age = current_age(request_time=100, response_time=102, now=102, age_header="40")
        self.assertEqual(age, 42.0)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, age_header="-3")
        self.assertEqual(age, 0.0)

    def test_order_violations_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=110, response_time=100, now=120)
        with self.assertRaises(ValueError):
            current_age(request_time=100, response_time=130, now=120)

    def test_type_checks(self) -> None:
        with self.assertRaises(TypeError):
            current_age(request_time="1", response_time=1, now=2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(request_time=True, response_time=1, now=2)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_store(self) -> None:
        decision = decide_cache_action(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=60", shared=False, age=60)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        # Shared cache: lifetime 120, so age 100 is fresh.
        shared = decide_cache_action(None, "max-age=60, s-maxage=120", shared=True, age=100)
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(shared.freshness_lifetime, 120)
        # Private cache ignores s-maxage: lifetime 60, so age 100 is stale.
        private = decide_cache_action(None, "max-age=60, s-maxage=120", shared=False, age=100)
        self.assertEqual(private.action, "revalidate")
        self.assertEqual(private.freshness_lifetime, 60)

    def test_no_store_takes_precedence(self) -> None:
        self.assertEqual(decide_cache_action(None, "no-store, max-age=60", shared=False, age=0).action, "bypass")
        self.assertEqual(decide_cache_action("no-store", "max-age=60", shared=True, age=0).action, "bypass")
        self.assertEqual(decide_cache_action("no-store", "max-age=60, no-cache", shared=False, age=0).action, "bypass")

    def test_private_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(decide_cache_action(None, "private, max-age=60", shared=True, age=0).action, "bypass")
        self.assertEqual(decide_cache_action(None, "private, max-age=60", shared=False, age=0).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide_cache_action(None, "no-cache, max-age=60", shared=False, age=0).action, "revalidate")
        self.assertEqual(decide_cache_action("No-Cache", "max-age=60", shared=False, age=0).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        inside = decide_cache_action(None, response, shared=False, age=90)
        self.assertEqual(inside.action, "serve_stale")
        boundary = decide_cache_action(None, response, shared=False, age=80)
        self.assertEqual(boundary.action, "serve_stale")
        outside = decide_cache_action(None, response, shared=False, age=91)
        self.assertEqual(outside.action, "revalidate")

    def test_no_lifetime_revalidates(self) -> None:
        decision = decide_cache_action(None, "public", shared=True, age=0)
        self.assertEqual(decision.action, "revalidate")
        self.assertIsNone(decision.freshness_lifetime)

    def test_request_max_age_below_age_revalidates(self) -> None:
        self.assertEqual(decide_cache_action("max-age=5", "max-age=60", shared=False, age=10).action, "revalidate")
        self.assertEqual(decide_cache_action("max-age=20", "max-age=60", shared=False, age=10).action, "store_fresh")

    def test_malformed_headers_do_not_crash(self) -> None:
        decision = decide_cache_action("max-age=-1", "max-age=abc", shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")
        self.assertIsNone(decision.freshness_lifetime)

    def test_invalid_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide_cache_action(None, "max-age=1", shared=False, age=-1)
        with self.assertRaises(TypeError):
            decide_cache_action(None, "max-age=1", shared=False, age="1")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
