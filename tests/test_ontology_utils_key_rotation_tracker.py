import unittest

from repo_ready.ontology_utils_key_rotation_tracker import (
    KeyRotationTracker,
    PendingObject,
    TenantStatus,
)

PUBLIC = "public-repo"
PRIVATE = "private-repo"


def _tracker() -> KeyRotationTracker:
    tracker = KeyRotationTracker()
    tracker.register_tenant(PUBLIC)
    tracker.register_tenant(PRIVATE, initial_version=3)
    return tracker


class TestRegistration(unittest.TestCase):
    def test_initial_versions(self) -> None:
        tracker = _tracker()
        self.assertEqual(tracker.current_version(PUBLIC), 1)
        self.assertEqual(tracker.current_version(PRIVATE), 3)
        self.assertEqual(tracker.tenants(), (PRIVATE, PUBLIC))

    def test_duplicate_tenant_rejected(self) -> None:
        tracker = _tracker()
        with self.assertRaises(ValueError):
            tracker.register_tenant(PUBLIC)
        self.assertEqual(tracker.current_version(PUBLIC), 1)

    def test_invalid_tenant_names(self) -> None:
        tracker = KeyRotationTracker()
        with self.assertRaises(ValueError):
            tracker.register_tenant("")
        with self.assertRaises(ValueError):
            tracker.register_tenant("   ")
        with self.assertRaises(TypeError):
            tracker.register_tenant(7)  # type: ignore[arg-type]
        self.assertEqual(tracker.tenants(), ())

    def test_invalid_initial_versions(self) -> None:
        tracker = KeyRotationTracker()
        with self.assertRaises(ValueError):
            tracker.register_tenant(PUBLIC, initial_version=0)
        with self.assertRaises(ValueError):
            tracker.register_tenant(PUBLIC, initial_version=-2)
        with self.assertRaises(TypeError):
            tracker.register_tenant(PUBLIC, initial_version=True)
        with self.assertRaises(TypeError):
            tracker.register_tenant(PUBLIC, initial_version=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            tracker.register_tenant(PUBLIC, initial_version="2")  # type: ignore[arg-type]
        self.assertEqual(tracker.tenants(), ())

    def test_unknown_tenant(self) -> None:
        tracker = _tracker()
        with self.assertRaises(ValueError):
            tracker.current_version("unknown")
        with self.assertRaises(ValueError):
            tracker.rotate("unknown")
        with self.assertRaises(ValueError):
            tracker.record_object("unknown", "obj", 1)
        with self.assertRaises(ValueError):
            tracker.pending("unknown")
        with self.assertRaises(ValueError):
            tracker.status("unknown")


class TestRotation(unittest.TestCase):
    def test_rotate_increments_by_default(self) -> None:
        tracker = _tracker()
        self.assertEqual(tracker.rotate(PUBLIC), 2)
        self.assertEqual(tracker.rotate(PUBLIC), 3)
        self.assertEqual(tracker.current_version(PUBLIC), 3)
        self.assertEqual(tracker.current_version(PRIVATE), 3)

    def test_rotate_to_explicit_version(self) -> None:
        tracker = _tracker()
        self.assertEqual(tracker.rotate(PRIVATE, 10), 10)
        self.assertEqual(tracker.current_version(PRIVATE), 10)

    def test_rotate_must_increase(self) -> None:
        tracker = _tracker()
        with self.assertRaises(ValueError):
            tracker.rotate(PRIVATE, 3)
        with self.assertRaises(ValueError):
            tracker.rotate(PRIVATE, 2)
        with self.assertRaises(ValueError):
            tracker.rotate(PRIVATE, 0)
        with self.assertRaises(TypeError):
            tracker.rotate(PRIVATE, False)
        self.assertEqual(tracker.current_version(PRIVATE), 3)


class TestObjects(unittest.TestCase):
    def test_no_pending_before_rotation(self) -> None:
        tracker = _tracker()
        tracker.record_object(PUBLIC, "a", 1)
        tracker.record_object(PRIVATE, "b", 3)
        self.assertEqual(tracker.pending(), ())

    def test_rotation_flags_stale_objects(self) -> None:
        tracker = _tracker()
        tracker.record_object(PUBLIC, "z", 1)
        tracker.record_object(PUBLIC, "a", 1)
        tracker.record_object(PRIVATE, "m", 2)
        tracker.record_object(PRIVATE, "n", 3)
        tracker.rotate(PUBLIC)
        self.assertEqual(
            tracker.pending(),
            (
                PendingObject(PRIVATE, "m", 2, 3),
                PendingObject(PUBLIC, "a", 1, 2),
                PendingObject(PUBLIC, "z", 1, 2),
            ),
        )
        self.assertEqual(
            tracker.pending(PUBLIC),
            (PendingObject(PUBLIC, "a", 1, 2), PendingObject(PUBLIC, "z", 1, 2)),
        )

    def test_versions_behind(self) -> None:
        tracker = _tracker()
        tracker.record_object(PRIVATE, "old", 1)
        tracker.rotate(PRIVATE, 5)
        (item,) = tracker.pending(PRIVATE)
        self.assertEqual(item.versions_behind, 4)

    def test_record_rejects_future_version(self) -> None:
        tracker = _tracker()
        with self.assertRaises(ValueError):
            tracker.record_object(PUBLIC, "a", 2)
        self.assertEqual(tracker.status(PUBLIC).total_objects, 0)

    def test_record_rejects_invalid_input(self) -> None:
        tracker = _tracker()
        with self.assertRaises(ValueError):
            tracker.record_object(PUBLIC, "", 1)
        with self.assertRaises(TypeError):
            tracker.record_object(PUBLIC, None, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tracker.record_object(PUBLIC, "a", 0)
        with self.assertRaises(TypeError):
            tracker.record_object(PUBLIC, "a", "1")  # type: ignore[arg-type]
        self.assertEqual(tracker.status(PUBLIC).total_objects, 0)

    def test_rerecord_replaces_version(self) -> None:
        tracker = _tracker()
        tracker.record_object(PRIVATE, "doc", 1)
        tracker.record_object(PRIVATE, "doc", 3)
        self.assertEqual(tracker.pending(PRIVATE), ())
        self.assertEqual(tracker.status(PRIVATE).total_objects, 1)

    def test_mark_reencrypted(self) -> None:
        tracker = _tracker()
        tracker.record_object(PUBLIC, "a", 1)
        tracker.rotate(PUBLIC)
        tracker.mark_reencrypted(PUBLIC, "a")
        self.assertEqual(tracker.pending(PUBLIC), ())
        with self.assertRaises(ValueError):
            tracker.mark_reencrypted(PUBLIC, "missing")

    def test_remove_object(self) -> None:
        tracker = _tracker()
        tracker.record_object(PUBLIC, "a", 1)
        tracker.rotate(PUBLIC)
        tracker.remove_object(PUBLIC, "a")
        self.assertEqual(tracker.pending(), ())
        with self.assertRaises(ValueError):
            tracker.remove_object(PUBLIC, "a")

    def test_objects_are_scoped_per_tenant(self) -> None:
        tracker = _tracker()
        tracker.record_object(PUBLIC, "shared", 1)
        tracker.record_object(PRIVATE, "shared", 3)
        tracker.rotate(PUBLIC)
        self.assertEqual(tracker.pending(), (PendingObject(PUBLIC, "shared", 1, 2),))
        with self.assertRaises(ValueError):
            tracker.mark_reencrypted(PRIVATE, "other")


class TestStatus(unittest.TestCase):
    def test_status_groups_pending_by_version(self) -> None:
        tracker = _tracker()
        tracker.record_object(PRIVATE, "a", 1)
        tracker.record_object(PRIVATE, "b", 2)
        tracker.record_object(PRIVATE, "c", 2)
        tracker.record_object(PRIVATE, "d", 3)
        status = tracker.status(PRIVATE)
        self.assertEqual(
            status,
            TenantStatus(
                tenant=PRIVATE,
                current_version=3,
                total_objects=4,
                pending_objects=3,
                pending_by_version=((1, 1), (2, 2)),
            ),
        )
        self.assertFalse(status.fully_rotated)

    def test_report_is_sorted_and_deterministic(self) -> None:
        tracker = _tracker()
        tracker.record_object(PUBLIC, "a", 1)
        report = tracker.report()
        self.assertEqual([s.tenant for s in report], [PRIVATE, PUBLIC])
        self.assertTrue(all(s.fully_rotated for s in report))
        self.assertEqual(report, tracker.report())

    def test_empty_tracker(self) -> None:
        tracker = KeyRotationTracker()
        self.assertEqual(tracker.tenants(), ())
        self.assertEqual(tracker.pending(), ())
        self.assertEqual(tracker.report(), ())


if __name__ == "__main__":
    unittest.main()
