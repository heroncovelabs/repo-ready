"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request bodies and responses -- and
returns a :class:`DiffResult` holding sorted :class:`Change` records plus a
``has_breaking_changes`` verdict suitable for a CI gate.

Breaking changes:

* ``path_removed`` / ``method_removed`` -- an endpoint disappeared.
* ``required_parameter_added`` -- a parameter is required now and was not
  required (or did not exist) before.
* ``required_field_added`` -- a request schema property is required now and
  was not required (or did not exist) before.
* ``enum_narrowed`` -- an enum lost values, or a schema gained an enum.
* ``type_changed`` -- a schema's ``type`` differs.
* ``response_removed`` -- a response status code disappeared.
* ``response_property_removed`` -- a response schema property disappeared.

Non-breaking changes:

* ``path_added`` / ``method_added`` / ``response_added``.
* ``optional_parameter_added`` / ``optional_field_added`` /
  ``response_property_added``.
* ``enum_widened`` -- an enum gained values.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are walked once per ``$ref`` pair.  Request and response schemas are
compared per media type present in both documents.

Locations name where a change happened, e.g. ``parameter query:limit``,
``request application/json $.address.zip`` or
``response 200 application/json $.items[].id``.  Changes are sorted by path,
method, location, kind and message, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    """

    kind: str
    path: str
    method: str | None
    location: str
    breaking: bool
    message: str

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method or "", self.location, self.kind, self.message)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted changes and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


Emit = Callable[[str, str, bool, str], None]


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref seen."""
    ref_seen: str | None = None
    visited: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in visited:
            raise ValueError(f"circular $ref {ref!r}")
        visited.add(ref)
        ref_seen = ref
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node), ref_seen


def _parameters(document: Mapping, *declared: object) -> dict[tuple[str, str], bool]:
    """Map ``(location, name)`` to whether the parameter is required.

    Later ``declared`` lists override earlier ones, so pass path-level
    parameters first and operation-level parameters last.
    """
    result: dict[tuple[str, str], bool] = {}
    for entries in declared:
        for entry in entries if isinstance(entries, list) else ():
            parameter, _ = _resolve(document, entry)
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _responses(operation: Mapping) -> dict[str, object]:
    """Map status codes, normalised to strings, to their response objects."""
    return {str(code): response for code, response in _mapping(operation.get("responses")).items()}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self._add("path_removed", path, None, "", True, f"path {path} was removed")
            elif path not in old_paths:
                self._add("path_added", path, None, "", False, f"path {path} was added")
            else:
                self._diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        self.changes.sort(key=Change.sort_key)
        return DiffResult(tuple(self.changes))

    def _add(
        self, kind: str, path: str, method: str | None, location: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(kind, path, method, location, breaking, message))

    def _diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self._add("method_removed", path, method, "", True, f"{route} was removed")
            elif old_op is None:
                self._add("method_added", path, method, "", False, f"{route} was added")
            else:
                self._diff_operation(path, method, old_item, new_item)

    def _diff_operation(self, path: str, method: str, old_item: Mapping, new_item: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])

        def emit(kind: str, location: str, breaking: bool, message: str) -> None:
            self._add(kind, path, method, location, breaking, f"{route}: {message}")

        self._diff_parameters(
            _parameters(self.base, old_item.get("parameters"), old_op.get("parameters")),
            _parameters(self.candidate, new_item.get("parameters"), new_op.get("parameters")),
            emit,
        )
        self._diff_request(old_op.get("requestBody"), new_op.get("requestBody"), emit)
        self._diff_responses(_responses(old_op), _responses(new_op), emit)

    def _diff_parameters(
        self, old: dict[tuple[str, str], bool], new: dict[tuple[str, str], bool], emit: Emit
    ) -> None:
        for (location, name), required in new.items():
            where = f"parameter {location}:{name}"
            label = f"{location} parameter {name!r}"
            if required and not old.get((location, name), False):
                emit("required_parameter_added", where, True, f"{label} is now required")
            elif not required and (location, name) not in old:
                emit("optional_parameter_added", where, False, f"optional {label} was added")

    def _content(self, document: Mapping, node: object) -> Mapping:
        body, _ = _resolve(document, node)
        return _mapping(body.get("content"))

    def _diff_request(self, old_body: object, new_body: object, emit: Emit) -> None:
        old_content = self._content(self.base, old_body)
        new_content = self._content(self.candidate, new_body)
        for media in sorted(old_content.keys() & new_content.keys()):
            self._diff_schema(
                _mapping(old_content[media]).get("schema"),
                _mapping(new_content[media]).get("schema"),
                f"request {media}", "$", "request", emit, frozenset(),
            )

    def _diff_responses(self, old: Mapping, new: Mapping, emit: Emit) -> None:
        for status in sorted(old.keys() | new.keys()):
            old_response, new_response = old.get(status), new.get(status)
            where = f"response {status}"
            if new_response is None:
                emit("response_removed", where, True, f"response {status} was removed")
            elif old_response is None:
                emit("response_added", where, False, f"response {status} was added")
            else:
                old_content = self._content(self.base, old_response)
                new_content = self._content(self.candidate, new_response)
                for media in sorted(old_content.keys() & new_content.keys()):
                    self._diff_schema(
                        _mapping(old_content[media]).get("schema"),
                        _mapping(new_content[media]).get("schema"),
                        f"{where} {media}", "$", "response", emit, frozenset(),
                    )

    def _diff_schema(
        self,
        old_node: object,
        new_node: object,
        prefix: str,
        pointer: str,
        direction: str,
        emit: Emit,
        active: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _resolve(self.base, old_node)
        new, new_ref = _resolve(self.candidate, new_node)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in active:
                return
            active = active | {(old_ref, new_ref)}
        where = f"{prefix} {pointer}"

        if "type" in old and "type" in new and old["type"] != new["type"]:
            message = f"{pointer} type changed from {old['type']!r} to {new['type']!r}"
            emit("type_changed", where, True, message)

        self._diff_enum(old.get("enum"), new.get("enum"), where, pointer, emit)

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{pointer}.{name}"
            field = f"{prefix} {child}"
            newly_required = name in new_required and name not in old_required
            if name in old_props and name in new_props:
                if direction == "request" and newly_required:
                    emit("required_field_added", field, True, f"field {child} is now required")
                self._diff_schema(
                    old_props[name], new_props[name], prefix, child, direction, emit, active
                )
            elif name in new_props:
                if direction == "response":
                    emit("response_property_added", field, False, f"property {child} was added")
                elif newly_required:
                    emit("required_field_added", field, True, f"required field {child} was added")
                else:
                    emit("optional_field_added", field, False, f"optional field {child} was added")
            elif direction == "response":
                emit("response_property_removed", field, True, f"property {child} was removed")

        if "items" in old and "items" in new:
            self._diff_schema(
                old["items"], new["items"], prefix, f"{pointer}[]", direction, emit, active
            )

    @staticmethod
    def _diff_enum(
        old_enum: object, new_enum: object, where: str, pointer: str, emit: Emit
    ) -> None:
        if not isinstance(new_enum, list):
            return
        if not isinstance(old_enum, list):
            emit("enum_narrowed", where, True, f"{pointer} is now restricted to {new_enum!r}")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            emit("enum_narrowed", where, True, f"{pointer} enum lost {removed!r}")
        if added:
            emit("enum_widened", where, False, f"{pointer} enum gained {added!r}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is ``True`` when any change would
        break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
