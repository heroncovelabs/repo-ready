"""Track per-tenant encryption key versions and flag objects pending re-encryption.

Each tenant owns a monotonically increasing sequence of key versions, starting
at ``1``. Rotating a tenant's key registers a new, strictly higher version that
becomes current. Every encrypted object records the tenant and the key version
it was written with; an object is *pending re-encryption* when that version is
older than the tenant's current version.

The tracker is a pure in-memory structure: it never touches keys or object
payloads, only version numbers. All queries return results in a stable order
(tenant, then object id) so reports are deterministic. Invalid input raises
``ValueError`` (bad values) or ``TypeError`` (wrong types) and leaves the
tracker unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PendingObject:
    """An object encrypted with a key version older than its tenant's current one."""

    tenant: str
    object_id: str
    key_version: int
    current_version: int

    @property
    def versions_behind(self) -> int:
        return self.current_version - self.key_version


@dataclass(frozen=True)
class TenantStatus:
    """Rotation summary for one tenant.

    ``pending_by_version`` maps each stale key version to the number of
    objects still encrypted with it, ordered by version.
    """

    tenant: str
    current_version: int
    total_objects: int
    pending_objects: int
    pending_by_version: tuple[tuple[int, int], ...]

    @property
    def fully_rotated(self) -> bool:
        return self.pending_objects == 0


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _check_version(value: object) -> int:
    # bool is a subclass of int but never a meaningful key version.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"key version must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"key version must be >= 1, got {value}")
    return value


class KeyRotationTracker:
    """Per-tenant key version registry with object re-encryption tracking."""

    def __init__(self) -> None:
        self._current: dict[str, int] = {}
        self._objects: dict[str, dict[str, int]] = {}

    def register_tenant(self, tenant: str, initial_version: int = 1) -> None:
        """Start tracking ``tenant`` with ``initial_version`` as its current key."""
        tenant = _check_name(tenant, "tenant")
        version = _check_version(initial_version)
        if tenant in self._current:
            raise ValueError(f"tenant {tenant!r} is already registered")
        self._current[tenant] = version
        self._objects[tenant] = {}

    def rotate(self, tenant: str, new_version: int | None = None) -> int:
        """Make a newer key version current for ``tenant`` and return it.

        Without ``new_version`` the current version is incremented by one. An
        explicit version must be strictly greater than the current one.
        """
        current = self.current_version(tenant)
        if new_version is None:
            version = current + 1
        else:
            version = _check_version(new_version)
            if version <= current:
                raise ValueError(
                    f"new key version {version} for tenant {tenant!r} must be "
                    f"greater than current version {current}"
                )
        self._current[tenant] = version
        return version

    def current_version(self, tenant: str) -> int:
        """Return the current key version of a registered ``tenant``."""
        tenant = _check_name(tenant, "tenant")
        try:
            return self._current[tenant]
        except KeyError:
            raise ValueError(f"unknown tenant {tenant!r}") from None

    def record_object(self, tenant: str, object_id: str, key_version: int) -> None:
        """Record that ``object_id`` is (re-)encrypted with ``key_version``.

        Recording an existing object again replaces its key version, which is
        how a completed re-encryption is reported. Versions newer than the
        tenant's current key are rejected.
        """
        current = self.current_version(tenant)
        object_id = _check_name(object_id, "object_id")
        version = _check_version(key_version)
        if version > current:
            raise ValueError(
                f"object {object_id!r} uses key version {version}, newer than "
                f"tenant {tenant!r} current version {current}"
            )
        self._objects[tenant][object_id] = version

    def mark_reencrypted(self, tenant: str, object_id: str) -> None:
        """Record that a known object was re-encrypted with the current key."""
        current = self.current_version(tenant)
        object_id = _check_name(object_id, "object_id")
        objects = self._objects[tenant]
        if object_id not in objects:
            raise ValueError(f"unknown object {object_id!r} for tenant {tenant!r}")
        objects[object_id] = current

    def remove_object(self, tenant: str, object_id: str) -> None:
        """Stop tracking a deleted object."""
        self.current_version(tenant)
        object_id = _check_name(object_id, "object_id")
        objects = self._objects[tenant]
        if object_id not in objects:
            raise ValueError(f"unknown object {object_id!r} for tenant {tenant!r}")
        del objects[object_id]

    def tenants(self) -> tuple[str, ...]:
        """Registered tenants in sorted order."""
        return tuple(sorted(self._current))

    def pending(self, tenant: str | None = None) -> tuple[PendingObject, ...]:
        """Objects pending re-encryption, for one tenant or all of them.

        Results are sorted by tenant, then object id.
        """
        tenants = self.tenants() if tenant is None else (_check_name(tenant, "tenant"),)
        result: list[PendingObject] = []
        for name in tenants:
            current = self.current_version(name)
            objects = self._objects[name]
            for object_id in sorted(objects):
                version = objects[object_id]
                if version < current:
                    result.append(PendingObject(name, object_id, version, current))
        return tuple(result)

    def status(self, tenant: str) -> TenantStatus:
        """Summarize rotation progress for one tenant."""
        current = self.current_version(tenant)
        objects = self._objects[tenant]
        counts: dict[int, int] = {}
        for version in objects.values():
            if version < current:
                counts[version] = counts.get(version, 0) + 1
        return TenantStatus(
            tenant=tenant,
            current_version=current,
            total_objects=len(objects),
            pending_objects=sum(counts.values()),
            pending_by_version=tuple(sorted(counts.items())),
        )

    def report(self) -> tuple[TenantStatus, ...]:
        """Status of every registered tenant, sorted by tenant."""
        return tuple(self.status(name) for name in self.tenants())
