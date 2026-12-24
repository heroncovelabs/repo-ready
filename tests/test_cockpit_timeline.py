import unittest

from repo_ready.cockpit_timeline import format_event_feed


def event(timestamp: str, step_id: str, kind: str, summary: str) -> dict[str, str]:
    return {"timestamp": timestamp, "step_id": step_id, "kind": kind, "summary": summary}


class TestFormatEventFeed(unittest.TestCase):
    def test_formats_single_event(self) -> None:
        feed = format_event_feed([event("2026-01-02T03:04:05Z", "lint", "failed", "3 errors")])
        self.assertEqual(feed, ["[2026-01-02T03:04:05Z] lint: failed - 3 errors"])

    def test_empty_list_gives_empty_feed(self) -> None:
        self.assertEqual(format_event_feed([]), [])

    def test_orders_by_timestamp_first(self) -> None:
        feed = format_event_feed(
            [
                event("2026-01-02T00:00:00Z", "a", "started", "late"),
                event("2026-01-01T00:00:00Z", "z", "finished", "early"),
            ]
        )
        self.assertEqual(
            feed,
            [
                "[2026-01-01T00:00:00Z] z: finished - early",
                "[2026-01-02T00:00:00Z] a: started - late",
            ],
        )

    def test_orders_by_step_then_kind_for_equal_timestamps(self) -> None:
        ts = "2026-01-01T00:00:00Z"
        feed = format_event_feed(
            [
                event(ts, "test", "started", "s3"),
                event(ts, "build", "started", "s2"),
                event(ts, "build", "finished", "s1"),
            ]
        )
        self.assertEqual(
            feed,
            [
                f"[{ts}] build: finished - s1",
                f"[{ts}] build: started - s2",
                f"[{ts}] test: started - s3",
            ],
        )

    def test_input_order_does_not_change_output(self) -> None:
        items = [
            event("2026-01-03T00:00:00Z", "c", "k", "x"),
            event("2026-01-01T00:00:00Z", "a", "k", "y"),
            event("2026-01-02T00:00:00Z", "b", "k", "z"),
        ]
        self.assertEqual(format_event_feed(items), format_event_feed(list(reversed(items))))

    def test_does_not_mutate_input(self) -> None:
        items = [event("2026-01-02T00:00:00Z", "b", "k", "x"), event("2026-01-01T00:00:00Z", "a", "k", "y")]
        format_event_feed(items)
        self.assertEqual(items[0]["step_id"], "b")

    def test_newlines_and_tabs_are_flattened(self) -> None:
        feed = format_event_feed([event("t1", "step", "kind", "line one\nline\ttwo\r\nthree")])
        self.assertEqual(feed, ["[t1] step: kind - line one line two three"])

    def test_control_characters_are_removed_from_all_fields(self) -> None:
        feed = format_event_feed([event("t\x001", "st\x1bep", "ki\x7fnd", "ok\x07")])
        self.assertEqual(feed, ["[t 1] st ep: ki nd - ok"])

    def test_whitespace_is_collapsed_and_stripped(self) -> None:
        feed = format_event_feed([event("  t1  ", " step ", "kind", "   many   spaces  ")])
        self.assertEqual(feed, ["[t1] step: kind - many spaces"])

    def test_sanitized_values_drive_ordering(self) -> None:
        feed = format_event_feed(
            [
                event("t1", "b", "k", "second"),
                event("t1\n", "a", "k", "first"),
            ]
        )
        self.assertEqual(feed, ["[t1] a: k - first", "[t1] b: k - second"])

    def test_extra_keys_are_ignored(self) -> None:
        item = event("t1", "s", "k", "msg")
        item["extra"] = "ignored"
        self.assertEqual(format_event_feed([item]), ["[t1] s: k - msg"])

    def test_empty_summary_is_kept(self) -> None:
        self.assertEqual(format_event_feed([event("t1", "s", "k", "")]), ["[t1] s: k - "])

    def test_missing_key_raises(self) -> None:
        for key in ("timestamp", "step_id", "kind", "summary"):
            item = event("t1", "s", "k", "msg")
            del item[key]
            with self.subTest(key=key):
                with self.assertRaises(ValueError) as ctx:
                    format_event_feed([item])
                self.assertIn(key, str(ctx.exception))

    def test_missing_key_in_later_event_raises(self) -> None:
        with self.assertRaises(ValueError):
            format_event_feed([event("t1", "s", "k", "ok"), {"timestamp": "t2"}])

    def test_non_string_value_raises(self) -> None:
        item = event("t1", "s", "k", "msg")
        item["kind"] = None  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            format_event_feed([item])

    def test_non_mapping_event_raises(self) -> None:
        with self.assertRaises(ValueError):
            format_event_feed(["not an event"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
