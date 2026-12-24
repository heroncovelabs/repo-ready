"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec:

* ``paths`` and their HTTP methods;
* operation parameters (path-level merged with operation-level, keyed by
  ``in`` and ``name``; path parameters are always required);
* request body schemas, per media type present in both documents;
* response status codes and their schemas, per media type present in both.

Schemas are compared recursively through object ``properties`` and array
``items``, following local ``$ref`` pointers.  Each change is a
:class:`Change` whose ``kind`` is one of :data:`CHANGE_KINDS`; the kind alone
decides whether it is breaking:

Breaking
    ``path_removed``, ``operation_removed``, ``required_parameter_added``
    (new required parameter, or an optional one that became required),
    ``required_request_field_added`` (new required field, or an optional one
    that became required), ``response_status_removed``,
    ``response_property_removed``, ``enum_narrowed`` (allowed values removed,
    or an enum introduced) and ``type_changed``.
Non-breaking
    ``path_added``, ``operation_added``, ``optional_parameter_added``,
    ``parameter_removed``, ``optional_request_field_added``,
    ``request_field_removed``, ``response_status_added``,
    ``response_property_added`` and ``enum_widened``.

Changes are sorted by path, method, location, field and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "Change",
    "DiffResult",
    "diff_openapi",
]

#: Every change kind, mapped to whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    "path_removed": True,
    "operation_removed": True,
    "required_parameter_added": True,
    "required_request_field_added": True,
    "response_status_removed": True,
    "response_property_removed": True,
    "enum_narrowed": True,
    "type_changed": True,
    "path_added": False,
    "operation_added": False,
    "optional_parameter_added": False,
    "parameter_removed": False,
    "optional_request_field_added": False,
    "request_field_removed": False,
    "response_status_added": False,
    "response_property_added": False,
    "enum_widened": False,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names where the change sits: ``"parameters"``,
    ``"requestBody <media type>"``, ``"responses"`` or
    ``"responses <status> <media type>"``; ``None`` for path and operation
    changes.  ``field`` is the parameter as ``<in>:<name>``, the status code,
    or the dotted schema pointer (``[]`` marks array items, ``""`` the root).
    """

    path: str
    method: str | None
    location: str | None
    field: str | None
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted changes and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _sort_key(change: Change) -> tuple[str, ...]:
    return (
        change.path,
        change.method or "",
        change.location or "",
        change.field or "",
        change.kind,
    )


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(document: Mapping, node: object) -> Mapping:
    """Resolve ``node`` and return it, or an empty mapping when it is absent."""
    node = _resolve(document, node)
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def emit(
        self,
        kind: str,
        path: str,
        method: str | None,
        location: str | None,
        field: str | None,
        message: str,
    ) -> None:
        self.changes.append(
            Change(path, method, location, field, kind, CHANGE_KINDS[kind], message)
        )

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base, self.base.get("paths"))
        new_paths = _mapping(self.candidate, self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.emit("path_removed", path, None, None, None, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.emit("path_added", path, None, None, None, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.diff_path(
                path,
                _mapping(self.base, old_paths[path]),
                _mapping(self.candidate, new_paths[path]),
            )
        return DiffResult(tuple(sorted(self.changes, key=_sort_key)))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.emit("operation_removed", path, method, None, None, f"{route} was removed")
            elif old_op is None:
                self.emit("operation_added", path, method, None, None, f"{route} was added")
            else:
                old_op = _mapping(self.base, old_op)
                new_op = _mapping(self.candidate, new_op)
                self.diff_parameters(
                    path,
                    method,
                    _parameters(self.base, old_item, old_op),
                    _parameters(self.candidate, new_item, new_op),
                )
                self.diff_request(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def diff_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            field = f"{location}:{name}"
            if key not in new:
                self.emit(
                    "parameter_removed", path, method, "parameters", field,
                    f"{route} no longer declares {location} parameter {name!r}",
                )
            elif new[key] and not old.get(key, False):
                self.emit(
                    "required_parameter_added", path, method, "parameters", field,
                    f"{route} now requires {location} parameter {name!r}",
                )
            elif key not in old:
                self.emit(
                    "optional_parameter_added", path, method, "parameters", field,
                    f"{route} accepts new optional {location} parameter {name!r}",
                )

    def diff_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_content = _content(self.base, old_op.get("requestBody"))
        new_content = _content(self.candidate, new_op.get("requestBody"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.diff_schema(
                path, method, f"requestBody {media_type}", True,
                old_content[media_type].get("schema"),
                new_content[media_type].get("schema"),
                "", frozenset(),
            )

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old_responses = _mapping(self.base, old_op.get("responses"))
        new_responses = _mapping(self.candidate, new_op.get("responses"))
        old_codes = {str(code): response for code, response in old_responses.items()}
        new_codes = {str(code): response for code, response in new_responses.items()}
        for code in sorted(old_codes.keys() - new_codes.keys()):
            self.emit(
                "response_status_removed", path, method, "responses", code,
                f"{route} no longer returns status {code}",
            )
        for code in sorted(new_codes.keys() - old_codes.keys()):
            self.emit(
                "response_status_added", path, method, "responses", code,
                f"{route} may now return status {code}",
            )
        for code in sorted(old_codes.keys() & new_codes.keys()):
            old_content = _content(self.base, old_codes[code])
            new_content = _content(self.candidate, new_codes[code])
            for media_type in sorted(old_content.keys() & new_content.keys()):
                self.diff_schema(
                    path, method, f"responses {code} {media_type}", False,
                    old_content[media_type].get("schema"),
                    new_content[media_type].get("schema"),
                    "", frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        is_request: bool,
        old_node: object,
        new_node: object,
        pointer: str,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old = _mapping(self.base, old_node)
        new = _mapping(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in seen:  # recursive schema already being compared
            return
        seen = seen | {pair}
        route = f"{method.upper()} {path} {location}"
        where = f"{route} field {pointer!r}" if pointer else route

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.emit(
                "type_changed", path, method, location, pointer,
                f"{where} changed type from {old_type!r} to {new_type!r}",
            )
            return

        self.diff_enum(path, method, location, pointer, where, old.get("enum"), new.get("enum"))

        old_props = _mapping(self.base, old.get("properties"))
        new_props = _mapping(self.candidate, new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{pointer}.{name}" if pointer else name
            if name not in new_props:
                kind = "request_field_removed" if is_request else "response_property_removed"
                self.emit(kind, path, method, location, child, f"{route} removed field {child!r}")
                continue
            if name not in old_props:
                if not is_request:
                    kind = "response_property_added"
                elif name in new_required:
                    kind = "required_request_field_added"
                else:
                    kind = "optional_request_field_added"
                self.emit(kind, path, method, location, child, f"{route} added field {child!r}")
                continue
            if is_request and name in new_required and name not in old_required:
                self.emit(
                    "required_request_field_added", path, method, location, child,
                    f"{route} now requires field {child!r}",
                )
            self.diff_schema(
                path, method, location, is_request,
                old_props[name], new_props[name], child, seen,
            )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, location, is_request,
                old["items"], new["items"], f"{pointer}[]", seen,
            )

    def diff_enum(
        self,
        path: str,
        method: str,
        location: str,
        pointer: str,
        where: str,
        old_enum: object,
        new_enum: object,
    ) -> None:
        if old_enum is None and new_enum is None:
            return
        if old_enum is None:
            self.emit(
                "enum_narrowed", path, method, location, pointer,
                f"{where} is now restricted to {new_enum!r}",
            )
            return
        if new_enum is None:
            self.emit(
                "enum_widened", path, method, location, pointer,
                f"{where} is no longer restricted to an enum",
            )
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.emit(
                "enum_narrowed", path, method, location, pointer,
                f"{where} no longer allows {removed!r}",
            )
        elif added:
            self.emit(
                "enum_widened", path, method, location, pointer,
                f"{where} now also allows {added!r}",
            )


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(in, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(document, entry)
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _content(document: Mapping, node: object) -> dict[str, Mapping]:
    """Map each media type of a request body or response to its media object."""
    content = _mapping(document, _mapping(document, node).get("content"))
    return {str(media_type): _mapping(document, media) for media_type, media in content.items()}


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location, field and kind, and whose ``has_breaking_changes`` is the
        gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a parameter lacks ``name``/``in``, or a ``$ref`` is
            not local, cannot be resolved, or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
