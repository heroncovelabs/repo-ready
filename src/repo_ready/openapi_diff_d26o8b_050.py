"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a *base* and a
*candidate* document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`OpenApiChange` per difference
and a ``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods: a removed endpoint is breaking, an added
  one is not.
* ``parameters`` (path level merged with operation level, keyed by ``in`` and
  ``name``): a removed parameter, a new required parameter and a parameter
  that became required are breaking; new optional parameters and parameters
  that became optional are not.
* ``requestBody``: removing it, making it required, or dropping a media type
  is breaking.  Its schema is compared as a *request* schema.
* ``responses``: a removed status code or media type is breaking, an added
  one is not.  Each schema is compared as a *response* schema.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/...``) are resolved against their own
document; recursive references are followed once.  Within a schema:

* a changed ``type`` and a narrowed (or newly introduced) ``enum`` are
  breaking; a widened (or dropped) ``enum`` is not;
* a removed property is breaking;
* an added property is non-breaking unless it is required in a request;
* a property becoming required breaks requests, and a property becoming
  optional breaks responses; the opposite moves are non-breaking.

Changes are sorted by path, method, location, kind and message so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Operation keys of a path item, as defined by OpenAPI 3.x.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation (``method`` is upper
    case).  ``location`` is a JSON Pointer fragment inside the operation,
    such as ``requestBody/content/application~1json/schema/properties/name``,
    and is empty for changes to the endpoint itself.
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
class OpenApiDiffReport:
    """The sorted changes found by :func:`compare_openapi`."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _child(location: str, *tokens: object) -> str:
    for token in tokens:
        escaped = str(token).replace("~", "~0").replace("/", "~1")
        location = f"{location}/{escaped}" if location else escaped
    return location


def _pointer(document: Mapping, ref: str) -> object:
    if not ref.startswith("#/"):
        return {}
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            return {}
        node = node[token]
    return node


def _deref(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` chains; return the target and the last ref used."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen:
            return {}, ref
        seen.add(ref)
        node = _pointer(document, ref)
    return node, ref


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, breaking: bool, message: str) -> None:
        self.changes.append(OpenApiChange(self.path, self.method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            old_item = _mapping(_deref(self.base, base_paths.get(path))[0])
            new_item = _mapping(_deref(self.candidate, candidate_paths.get(path))[0])
            for method in HTTP_METHODS:
                self.path, self.method = path, method.upper()
                old_op, new_op = old_item.get(method), new_item.get(method)
                if isinstance(old_op, Mapping) and not isinstance(new_op, Mapping):
                    self.add("endpoint_removed", "", True, f"{self.method} {path} was removed")
                elif isinstance(new_op, Mapping) and not isinstance(old_op, Mapping):
                    self.add("endpoint_added", "", False, f"{self.method} {path} was added")
                elif isinstance(old_op, Mapping):
                    self.compare_parameters(self.parameters(self.base, old_item, old_op),
                                            self.parameters(self.candidate, new_item, new_op))
                    self.compare_request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                    self.compare_responses(_mapping(old_op.get("responses")),
                                           _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters keyed by (in, name)."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _mapping(_deref(document, raw)[0])
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]) -> None:
        for key in sorted(set(old) | set(new)):
            where, name = key
            location = _child("parameters", where, name)
            label = f"{where} parameter {name!r}"
            if key not in new:
                self.add("parameter_removed", location, True, f"{label} was removed")
                continue
            new_required = bool(new[key].get("required")) or where == "path"
            if key not in old:
                if new_required:
                    self.add("required_parameter_added", location, True, f"required {label} was added")
                else:
                    self.add("parameter_added", location, False, f"optional {label} was added")
                continue
            old_required = bool(old[key].get("required")) or where == "path"
            if new_required and not old_required:
                self.add("parameter_became_required", location, True, f"{label} is now required")
            elif old_required and not new_required:
                self.add("parameter_became_optional", location, False, f"{label} is no longer required")
            self.compare_schema(old[key].get("schema"), new[key].get("schema"),
                                _child(location, "schema"), _REQUEST)

    def compare_request_body(self, old_raw: object, new_raw: object) -> None:
        old, new = _deref(self.base, old_raw)[0], _deref(self.candidate, new_raw)[0]
        if not isinstance(old, Mapping) and not isinstance(new, Mapping):
            return
        if not isinstance(new, Mapping):
            self.add("request_body_removed", "requestBody", True, "request body was removed")
            return
        new_required = bool(new.get("required"))
        if not isinstance(old, Mapping):
            state = "required" if new_required else "optional"
            self.add("request_body_added", "requestBody", new_required, f"{state} request body was added")
            return
        if new_required and not old.get("required"):
            self.add("request_body_became_required", "requestBody", True, "request body is now required")
        self.compare_content(old, new, "requestBody", _REQUEST)

    def compare_responses(self, old: Mapping, new: Mapping) -> None:
        old_by_status = {str(status): value for status, value in old.items()}
        new_by_status = {str(status): value for status, value in new.items()}
        for status in sorted(set(old_by_status) | set(new_by_status)):
            location = _child("responses", status)
            if status not in new_by_status:
                self.add("response_removed", location, True, f"response {status} was removed")
            elif status not in old_by_status:
                self.add("response_added", location, False, f"response {status} was added")
            else:
                self.compare_content(_mapping(_deref(self.base, old_by_status[status])[0]),
                                     _mapping(_deref(self.candidate, new_by_status[status])[0]),
                                     location, _RESPONSE)

    def compare_content(self, old: Mapping, new: Mapping, location: str, direction: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = _child(location, "content", media_type)
            if media_type not in new_content:
                self.add("media_type_removed", media_location, True, f"{direction} media type {media_type} was removed")
            elif media_type not in old_content:
                self.add("media_type_added", media_location, False, f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(_mapping(old_content[media_type]).get("schema"),
                                    _mapping(new_content[media_type]).get("schema"),
                                    _child(media_location, "schema"), direction)

    def compare_schema(self, old_raw: object, new_raw: object, location: str, direction: str,
                       active: frozenset[tuple[str | None, str | None]] = frozenset()) -> None:
        old, old_ref = _deref(self.base, old_raw)
        new, new_ref = _deref(self.candidate, new_raw)
        if old_ref or new_ref:
            if (old_ref, new_ref) in active:
                return
            active = active | {(old_ref, new_ref)}
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add("type_changed", location, True, f"{location} type changed from {old_type} to {new_type}")
        self.compare_enum(old.get("enum"), new.get("enum"), location)
        self.compare_properties(old, new, location, direction, active)
        if "items" in old and "items" in new:
            self.compare_schema(old["items"], new["items"], _child(location, "items"), direction, active)

    def compare_enum(self, old_enum: object, new_enum: object, location: str) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add("enum_widened", location, False, f"{location} no longer restricts values to an enum")
            return
        if old_enum is None:
            self.add("enum_narrowed", location, True, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            self.add("enum_narrowed", location, True,
                     f"{location} enum dropped {', '.join(sorted(old_values - new_values))}")
        if new_values - old_values:
            self.add("enum_widened", location, False,
                     f"{location} enum added {', '.join(sorted(new_values - old_values))}")

    def compare_properties(self, old: Mapping, new: Mapping, location: str, direction: str,
                           active: frozenset[tuple[str | None, str | None]]) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        is_request = direction == _REQUEST
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _child(location, "properties", name)
            if name not in new_properties:
                self.add("property_removed", property_location, True,
                         f"{direction} property {property_location} was removed")
            elif name not in old_properties:
                if is_request and name in new_required:
                    self.add("required_property_added", property_location, True,
                             f"required request property {property_location} was added")
                else:
                    self.add("property_added", property_location, False,
                             f"{direction} property {property_location} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add("property_became_required", property_location, is_request,
                             f"{direction} property {property_location} is now required")
                elif name in old_required and name not in new_required:
                    self.add("property_became_optional", property_location, not is_request,
                             f"{direction} property {property_location} is no longer required")
                self.compare_schema(old_properties[name], new_properties[name],
                                    property_location, direction, active)


def _sort_key(change: OpenApiChange) -> tuple[str, int, str, str, str]:
    method_order = HTTP_METHODS.index(change.method.lower())
    return (change.path, method_order, change.location, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location, kind
        and message, and whose ``has_breaking_changes`` is ``True`` when any
        change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
