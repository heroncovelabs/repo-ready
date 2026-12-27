"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (as dicts) and returns an :class:`OpenApiDiffReport` holding
one :class:`OpenApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

The comparison covers a subset of OpenAPI 3.x:

* operations: every HTTP method under every entry of ``paths``;
* parameters: path-level and operation-level, keyed by ``in`` and ``name``,
  including their ``required`` flag and ``schema``;
* request bodies: the ``required`` flag and each media type's ``schema``;
* responses: status codes and each media type's ``schema``.

Schemas are compared recursively through ``properties`` and ``items``.
Local ``$ref`` pointers (``#/...``) are resolved against their own document;
other references and combinators (``allOf``, ``oneOf``, ...) are not.

Whether a schema change breaks clients depends on the direction data flows.
In requests (parameters and bodies) clients send data, so a field that is
removed or becomes required is breaking, while a widened enum is not.  In
responses clients receive data, so a field that is removed or stops being
required is breaking, and so is a widened enum, since clients may meet values
they do not know.  A narrowed enum and a changed ``type`` are always
breaking.  Anything added that clients may ignore, such as an optional field,
a new endpoint or a new status code, is non-breaking.

Each change's ``location`` is a JSON Pointer into the operation, such as
``/requestBody/content/application~1json/schema/properties/name``; it is
empty for changes to the operation itself.  Changes are sorted by path,
method, location and kind, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation, ``location`` points into
    it, and ``old`` and ``new`` hold the compared values (``None`` when
    absent).
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    old: object
    new: object
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _child(location: str, *tokens: str) -> str:
    for token in tokens:
        location += "/" + str(token).replace("~", "~0").replace("/", "~1")
    return location


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object, seen: frozenset[str] = frozenset()) -> tuple[Mapping, frozenset[str]]:
    """Follow local ``$ref`` pointers; return the target and the refs taken."""
    node = _mapping(node)
    while isinstance(node.get("$ref"), str) and node["$ref"].startswith("#/") and node["$ref"] not in seen:
        ref = node["$ref"]
        seen = seen | {ref}
        target: object = document
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        node = _mapping(target)
    return node, seen


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, old: object, new: object, message: str) -> None:
        self.changes.append(
            OpenApiChange(self.path, self.method, location, kind, breaking, old, new, message)
        )

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            base_item, _ = _resolve(self.base, base_paths.get(path))
            candidate_item, _ = _resolve(self.candidate, candidate_paths.get(path))
            for method in HTTP_METHODS:
                self.path, self.method = path, method
                old_op, new_op = base_item.get(method), candidate_item.get(method)
                label = f"{method.upper()} {path}"
                if old_op is None and new_op is None:
                    continue
                if new_op is None:
                    self.add("", "endpoint_removed", True, label, None, f"{label} was removed")
                elif old_op is None:
                    self.add("", "endpoint_added", False, None, label, f"{label} was added")
                else:
                    self.compare_operation(base_item, _mapping(old_op), candidate_item, _mapping(new_op))

    def compare_operation(self, base_item: Mapping, old_op: Mapping, candidate_item: Mapping, new_op: Mapping) -> None:
        self.compare_parameters(
            self.parameters(self.base, base_item, old_op),
            self.parameters(self.candidate, candidate_item, new_op),
        )
        old_body, old_seen = _resolve(self.base, old_op.get("requestBody"))
        new_body, new_seen = _resolve(self.candidate, new_op.get("requestBody"))
        self.compare_request_body(old_body, new_body, old_seen, new_seen)
        self.compare_responses(_mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters, keyed by (in, name)."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter, _ = _resolve(document, raw)
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]) -> None:
        for key in sorted(set(old) | set(new)):
            where, name = key
            location = _child("/parameters", where, name)
            label = f"{where} parameter {name!r}"
            before, after = old.get(key), new.get(key)
            if after is None:
                self.add(location, "parameter_removed", True, name, None, f"{label} was removed")
                continue
            now_required = bool(after.get("required"))
            if before is None:
                if now_required:
                    self.add(location, "required_parameter_added", True, None, name, f"required {label} was added")
                else:
                    self.add(location, "parameter_added", False, None, name, f"optional {label} was added")
                continue
            was_required = bool(before.get("required"))
            if now_required and not was_required:
                self.add(location, "parameter_became_required", True, False, True, f"{label} is now required")
            elif was_required and not now_required:
                self.add(location, "parameter_became_optional", False, True, False, f"{label} is no longer required")
            self.compare_schema(
                before.get("schema"), after.get("schema"), _child(location, "schema"), _REQUEST
            )

    def compare_request_body(
        self, old: Mapping, new: Mapping, old_seen: frozenset[str], new_seen: frozenset[str]
    ) -> None:
        location = "/requestBody"
        if not old and not new:
            return
        now_required = bool(new.get("required"))
        if not new:
            self.add(location, "request_body_removed", True, "requestBody", None, "request body was removed")
            return
        if not old:
            if now_required:
                self.add(location, "required_request_body_added", True, None, "requestBody", "required request body was added")
            else:
                self.add(location, "request_body_added", False, None, "requestBody", "optional request body was added")
            return
        was_required = bool(old.get("required"))
        if now_required and not was_required:
            self.add(location, "request_body_became_required", True, False, True, "request body is now required")
        elif was_required and not now_required:
            self.add(location, "request_body_became_optional", False, True, False, "request body is no longer required")
        self.compare_content(old, new, location, _REQUEST, old_seen, new_seen)

    def compare_responses(self, old: Mapping, new: Mapping) -> None:
        # YAML loaders may yield integer status codes; normalise them to text.
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(set(old) | set(new)):
            location = _child("/responses", status)
            before, after = old.get(status), new.get(status)
            if after is None:
                self.add(location, "response_removed", True, status, None, f"response {status} was removed")
            elif before is None:
                self.add(location, "response_added", False, None, status, f"response {status} was added")
            else:
                old_response, old_seen = _resolve(self.base, before)
                new_response, new_seen = _resolve(self.candidate, after)
                self.compare_content(old_response, new_response, location, _RESPONSE, old_seen, new_seen)

    def compare_content(
        self, old: Mapping, new: Mapping, location: str, direction: str,
        old_seen: frozenset[str], new_seen: frozenset[str],
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = _child(location, "content", media_type)
            if media_type not in new_content:
                self.add(media_location, "media_type_removed", True, media_type, None, f"{direction} media type {media_type} was removed")
            elif media_type not in old_content:
                self.add(media_location, "media_type_added", False, None, media_type, f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    _child(media_location, "schema"),
                    direction,
                    old_seen,
                    new_seen,
                )

    def compare_schema(
        self, old: object, new: object, location: str, direction: str,
        old_seen: frozenset[str] = frozenset(), new_seen: frozenset[str] = frozenset(),
    ) -> None:
        old, old_seen = _resolve(self.base, old, old_seen)
        new, new_seen = _resolve(self.candidate, new, new_seen)
        if None not in (old.get("type"), new.get("type")) and old.get("type") != new.get("type"):
            self.add(location, "type_changed", True, old.get("type"), new.get("type"),
                     f"{location} type changed from {old.get('type')} to {new.get('type')}")
        self.compare_enum(old, new, location, direction)
        self.compare_properties(old, new, location, direction, old_seen, new_seen)
        if "items" in old and "items" in new:
            self.compare_schema(old["items"], new["items"], _child(location, "items"), direction, old_seen, new_seen)

    def compare_enum(self, old: Mapping, new: Mapping, location: str, direction: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        old_values = None if old_enum is None else {_canonical(value) for value in old_enum}
        new_values = None if new_enum is None else {_canonical(value) for value in new_enum}
        # A missing enum accepts every value.
        if new_values is not None and (old_values is None or old_values - new_values):
            dropped = "" if old_values is None else ", ".join(sorted(old_values - new_values))
            message = f"{location} enum dropped {dropped}" if dropped else f"{location} is now restricted to an enum"
            self.add(location, "enum_narrowed", True, old_enum, new_enum, message)
        if old_values is not None and (new_values is None or new_values - old_values):
            added = "" if new_values is None else ", ".join(sorted(new_values - old_values))
            message = f"{location} enum added {added}" if added else f"{location} no longer restricts values to an enum"
            self.add(location, "enum_widened", direction == _RESPONSE, old_enum, new_enum, message)

    def compare_properties(
        self, old: Mapping, new: Mapping, location: str, direction: str,
        old_seen: frozenset[str], new_seen: frozenset[str],
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        in_request = direction == _REQUEST
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _child(location, "properties", name)
            if name not in new_properties:
                self.add(property_location, "property_removed", True, name, None,
                         f"{direction} property {property_location} was removed")
            elif name not in old_properties:
                if in_request and name in new_required:
                    self.add(property_location, "required_property_added", True, None, name,
                             f"required request property {property_location} was added")
                else:
                    self.add(property_location, "property_added", False, None, name,
                             f"{direction} property {property_location} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add(property_location, "property_became_required", in_request, False, True,
                             f"{direction} property {property_location} is now required")
                elif name in old_required and name not in new_required:
                    self.add(property_location, "property_became_optional", not in_request, True, False,
                             f"{direction} property {property_location} is no longer required")
                self.compare_schema(
                    old_properties[name], new_properties[name], property_location, direction, old_seen, new_seen
                )


_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


def _sort_key(change: OpenApiChange) -> tuple:
    return (change.path, _METHOD_ORDER[change.method], change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the API changes from ``base`` to ``candidate``.

    Args:
        base: The current OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
