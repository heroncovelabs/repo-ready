"""Classify the differences between two OpenAPI 3.x documents.

Pure standard library.  :func:`compare_openapi` compares a ``base`` document
with a ``candidate`` one and returns an :class:`OpenApiDiff`: sorted
:class:`ChangeRecord` entries and the ``has_breaking_changes`` verdict.

Breaking changes:

``endpoint_removed``
    An operation (path and HTTP method) is gone.
``parameter_required``
    A parameter is new and required, or changed from optional to required.
``request_body_required``
    The request body is new and required, or changed from optional to required.
``request_property_required``
    A request schema field is newly listed in ``required``.
``enum_narrowed``
    An ``enum`` lost values, or was introduced where there was none.
``request_media_type_removed``, ``response_media_type_removed``
    A request or response content type is gone.
``response_status_removed``
    A response status code is gone.
``response_property_removed``
    A response schema property is gone.

Non-breaking changes: ``endpoint_added``, ``parameter_added`` (optional),
``parameter_removed``, ``request_body_added`` (optional),
``request_body_removed``, ``request_property_added`` (optional),
``request_property_removed``, ``enum_widened``, ``response_status_added`` and
``response_property_added``.

The supported schema subset is ``properties``, ``required``, ``enum``,
``items``, ``allOf`` and local ``$ref`` pointers, compared at any depth.
Keywords next to a schema ``$ref`` are merged with the referenced schema,
except in OpenAPI 3.0 documents, which ignore them.  Other keywords are ignored.  Paths are matched by their exact key.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``location`` is a dotted pointer within the operation, such as
    ``requestBody.application/json.properties.name``; it is empty when the
    change concerns the whole operation.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes and the gate verdict of one comparison."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, what: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{what} must be an object, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, what: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{what}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{what}: circular $ref {ref!r}")
        seen.add(ref)
        node = _target(document, ref, what)
    return _mapping(node, what)


def _target(document: Mapping, ref: str, what: str) -> object:
    """Return the node that the local pointer ``ref`` names, one hop only."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{what}: unresolved $ref {ref!r}")
        node = node[token]
    return node


def _enum_key(value: object) -> str:
    """Encode an enum value so that, for example, ``1`` and ``true`` differ."""
    return json.dumps(value, sort_keys=True, default=repr)


@dataclass
class _Schema:
    """The effective view of one or more schemas that all apply to a value."""

    ids: frozenset[int]
    properties: dict[str, list[object]]
    required: set[str]
    items: list[object]
    enum: set[str] | None


def _view(document: Mapping, sources: list[object]) -> _Schema:
    """Merge ``sources``, following ``$ref`` and ``allOf``.

    Keywords next to a ``$ref`` also apply, except in OpenAPI 3.0 documents,
    where the specification says they are ignored.
    """
    siblings_apply = not str(document.get("openapi", "")).startswith("3.0")
    view = _Schema(frozenset(), {}, set(), [], None)
    pending = list(sources)
    seen: set[int] = set()
    while pending:
        source = pending.pop(0)
        if isinstance(source, bool):  # OpenAPI 3.1 boolean schema
            continue
        # Resolving the whole chain rejects circular and unresolved pointers.
        schema = _resolve(document, source, "schema")
        if siblings_apply:
            schema = _mapping(source, "schema")
        if id(schema) in seen:
            continue
        seen.add(id(schema))
        if siblings_apply and "$ref" in schema:
            pending.append(_target(document, schema["$ref"], "schema"))
        all_of = schema.get("allOf", [])
        required = schema.get("required", [])
        enum = schema.get("enum")
        if not isinstance(all_of, list):
            raise ValueError("schema 'allOf' must be an array")
        if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
            raise ValueError("schema 'required' must be an array of strings")
        if enum is not None and not isinstance(enum, list):
            raise ValueError("schema 'enum' must be an array")
        pending.extend(all_of)
        view.required.update(required)
        if enum is not None:
            values = {_enum_key(value) for value in enum}
            view.enum = values if view.enum is None else view.enum & values
        for name, child in _mapping(schema.get("properties"), "schema 'properties'").items():
            view.properties.setdefault(str(name), []).append(child)
        if "items" in schema:
            view.items.append(schema["items"])
    view.ids = frozenset(seen)
    return view


class _Comparison:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.route = ("", "")

    def add(self, kind: str, location: str, breaking: bool, detail: str = "") -> None:
        path, method = self.route
        parts = (f"{method.upper()} {path}", location, kind.replace("_", " "), detail)
        message = ": ".join(part for part in parts if part)
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def schema(
        self,
        old_sources: list[object],
        new_sources: list[object],
        location: str,
        request: bool,
        enums: bool = True,
        ancestors: frozenset = frozenset(),
    ) -> None:
        """Compare two schemas; ``enums`` is false when one side does not exist."""
        old = _view(self.base, old_sources)
        new = _view(self.candidate, new_sources)
        key = (old.ids, new.ids)
        if key in ancestors:  # recursive schema already being compared
            return
        ancestors = ancestors | {key}
        if enums:
            self.enum(old.enum, new.enum, location)

        side = "request" if request else "response"
        if request:
            for name in new.required - old.required:
                self.add("request_property_required", f"{location}.properties.{name}", True)
        for name in old.properties.keys() - new.properties.keys():
            self.add(f"{side}_property_removed", f"{location}.properties.{name}", not request)
        for name in new.properties.keys() - old.properties.keys():
            if not (request and name in new.required):
                self.add(f"{side}_property_added", f"{location}.properties.{name}", False)
        for name in old.properties.keys() & new.properties.keys():
            self.schema(
                old.properties[name], new.properties[name],
                f"{location}.properties.{name}", request, enums, ancestors,
            )
        # A request can be tightened by new items, a response can lose old ones.
        if new.items if request else old.items:
            self.schema(
                old.items, new.items, f"{location}.items", request, enums, ancestors
            )

    def enum(self, old: set[str] | None, new: set[str] | None, location: str) -> None:
        if old == new:
            return
        if old is None:
            self.add("enum_narrowed", location, True, f"restricted to {', '.join(sorted(new))}")
        elif new is None:
            self.add("enum_widened", location, False, "restriction removed")
        elif old - new:
            self.add("enum_narrowed", location, True, f"removed {', '.join(sorted(old - new))}")
        else:
            self.add("enum_widened", location, False, f"added {', '.join(sorted(new - old))}")

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Return path-level parameters overridden by the operation's own."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, operation):
            declared = owner.get("parameters", [])
            if not isinstance(declared, list):
                raise ValueError("'parameters' must be an array")
            for entry in declared:
                parameter = _resolve(document, entry, "parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(place, name)] = parameter
        return result

    def compare_parameters(self, old: dict, new: dict) -> None:
        for key in old.keys() | new.keys():
            place, name = key
            location = f"parameters.{place}.{name}"
            if key not in new:
                self.add("parameter_removed", location, False)
                continue
            required = place == "path" or new[key].get("required") is True
            was_required = key in old and (
                place == "path" or old[key].get("required") is True
            )
            if required and not was_required:
                self.add("parameter_required", location, True)
            elif key not in old:
                self.add("parameter_added", location, False)
            if key in old:
                self.schema(
                    [old[key].get("schema", {})], [new[key].get("schema", {})],
                    location, True,
                )

    def request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old = _resolve(self.base, old_operation.get("requestBody"), "requestBody")
        new = _resolve(self.candidate, new_operation.get("requestBody"), "requestBody")
        existed = "requestBody" in old_operation
        if "requestBody" not in new_operation:
            if existed:
                self.add("request_body_removed", "requestBody", False)
            return
        required = new.get("required") is True
        if required and old.get("required") is not True:
            self.add("request_body_required", "requestBody", True)
        elif not existed:
            self.add("request_body_added", "requestBody", False)
        if not existed and not required:
            return
        old_content = _mapping(old.get("content"), "requestBody 'content'")
        new_content = _mapping(new.get("content"), "requestBody 'content'")
        for media in old_content.keys() - new_content.keys():
            self.add("request_media_type_removed", f"requestBody.{media}", True)
        # A newly required body makes every field it requires newly required.
        for media in new_content.keys() & old_content.keys() if existed else new_content:
            old_media = _mapping(old_content.get(media), "media type")
            new_media = _mapping(new_content[media], "media type")
            self.schema(
                [old_media.get("schema", {})], [new_media.get("schema", {})],
                f"requestBody.{media}", True, existed,
            )

    def responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old, new = (
            {
                str(status): response
                for status, response in _mapping(op.get("responses"), "'responses'").items()
                if not str(status).startswith("x-")
            }
            for op in (old_operation, new_operation)
        )
        for status in old.keys() - new.keys():
            self.add("response_status_removed", f"responses.{status}", True)
        for status in new.keys() - old.keys():
            self.add("response_status_added", f"responses.{status}", False)
        for status in old.keys() & new.keys():
            old_response = _resolve(self.base, old[status], "response")
            new_response = _resolve(self.candidate, new[status], "response")
            old_content = _mapping(old_response.get("content"), "response 'content'")
            new_content = _mapping(new_response.get("content"), "response 'content'")
            for media, old_media in old_content.items():
                location = f"responses.{status}.{media}"
                present = media in new_content
                if not present:
                    self.add("response_media_type_removed", location, True)
                new_media = _mapping(new_content.get(media), "media type")
                self.schema(
                    [_mapping(old_media, "media type").get("schema", {})],
                    [new_media.get("schema", {})],
                    location, False, present,
                )

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in old_paths.keys() | new_paths.keys():
            if str(path).startswith("x-"):
                continue
            old_item = _resolve(self.base, old_paths.get(path), f"base path {path}")
            new_item = _resolve(self.candidate, new_paths.get(path), f"candidate path {path}")
            for method in HTTP_METHODS:
                self.route = (path, method)
                in_old, in_new = method in old_item, method in new_item
                old = _mapping(old_item.get(method), f"base {method} {path}")
                new = _mapping(new_item.get(method), f"candidate {method} {path}")
                if in_old and not in_new:
                    self.add("endpoint_removed", "", True)
                elif in_new and not in_old:
                    self.add("endpoint_added", "", False)
                elif in_old:
                    self.compare_parameters(
                        self.parameters(self.base, old_item, old),
                        self.parameters(self.candidate, new_item, new),
                    )
                    self.request_body(old, new)
                    self.responses(old, new)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        HTTP_METHODS.index(change.method),
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, with ``has_breaking_changes`` true when any of
        them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(sorted(comparison.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
