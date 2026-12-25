"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (as already-parsed dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference plus
a ``has_breaking_changes`` gate verdict.

Only a subset of OpenAPI is compared:

* operations: every HTTP method under every entry of ``paths``;
* parameters: path-level and operation-level ``parameters``, keyed by
  ``in`` and ``name`` (operation-level entries override path-level ones);
* request bodies: ``requestBody.required`` and each media type's ``schema``;
* responses: status codes and each media type's ``schema``.

Schemas are compared on ``type``, ``enum``, ``properties`` and ``required``,
recursing into kept ``properties`` and ``items``.  Local ``$ref`` pointers
(``#/components/...``) are resolved against the document they appear in.

Breaking changes are removed endpoints, parameters, request or response
media types and response status codes; newly required parameters, request
bodies and request fields; changed types; narrowed enums; and removed or
no-longer-required response properties.  Additive optional parameters and
fields, new endpoints, new status codes and widened enums are non-breaking.
A request property that disappears is non-breaking: clients that still send
it are not rejected by the schema subset compared here.

Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_removed",
        "parameter_added_required",
        "parameter_became_required",
        "request_body_became_required",
        "request_media_type_removed",
        "request_property_added_required",
        "request_property_became_required",
        "response_removed",
        "response_media_type_removed",
        "response_property_removed",
        "response_property_became_optional",
        "type_changed",
        "enum_narrowed",
    }
)


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the upper-case HTTP method.  ``location`` names the part
    of the operation that changed, such as ``parameters.query.limit``,
    ``requestBody.application/json.properties.address.properties.zip`` or
    ``responses.200``; it is empty for whole-endpoint changes.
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
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _resolve(spec: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers in ``node`` until a non-reference is reached."""
    visited: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in visited:
            raise ValueError(f"unsupported or circular $ref: {ref!r}")
        visited.add(ref)
        node = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolvable $ref: {ref!r}")
            node = node[token]
    return node


def _join(location: str, *parts: str) -> str:
    return ".".join(part for part in (location, *parts) if part)


def _as_int(status: str) -> object:
    """Return ``status`` as an int when it is numeric; YAML loaders often produce int status keys."""
    return int(status) if status.isdigit() else status


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self._active: set[tuple[int, int]] = set()

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        label = f"{method} {path}"
        if location:
            label += f" {location}"
        self.changes.append(
            ApiChange(path, method, location, kind, kind in BREAKING_KINDS, f"{label}: {message}")
        )

    def compare_paths(self) -> None:
        old_paths = _resolve(self.base, self.base.get("paths")) or {}
        new_paths = _resolve(self.candidate, self.candidate.get("paths")) or {}
        for path in sorted(set(old_paths) | set(new_paths)):
            old_item = _resolve(self.base, old_paths.get(path)) or {}
            new_item = _resolve(self.candidate, new_paths.get(path)) or {}
            for method in HTTP_METHODS:
                old_op, new_op = old_item.get(method), new_item.get(method)
                label = method.upper()
                if old_op is None and new_op is None:
                    continue
                if new_op is None:
                    self.add(path, label, "", "endpoint_removed", "endpoint was removed")
                elif old_op is None:
                    self.add(path, label, "", "endpoint_added", "endpoint was added")
                else:
                    self.compare_operation(path, label, old_item, old_op, new_item, new_op)

    def compare_operation(
        self, path: str, method: str, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        self.compare_parameters(
            path, method, self.parameters(self.base, old_item, old_op), self.parameters(self.candidate, new_item, new_op)
        )
        self.compare_request_body(
            path, method, _resolve(self.base, old_op.get("requestBody")) or {},
            _resolve(self.candidate, new_op.get("requestBody")) or {},
        )
        self.compare_responses(
            path, method, old_op.get("responses") or {}, new_op.get("responses") or {}
        )

    @staticmethod
    def parameters(spec: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for entry in (*(item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = _resolve(spec, entry)
            merged[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return merged

    def compare_parameters(
        self, path: str, method: str, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(old) | set(new)):
            location = _join("parameters", *key)
            old_param, new_param = old.get(key), new.get(key)
            if new_param is None:
                self.add(path, method, location, "parameter_removed", "parameter was removed")
                continue
            new_required = bool(new_param.get("required"))
            if old_param is None:
                if new_required:
                    self.add(path, method, location, "parameter_added_required", "required parameter was added")
                else:
                    self.add(path, method, location, "parameter_added_optional", "optional parameter was added")
                continue
            old_required = bool(old_param.get("required"))
            if new_required and not old_required:
                self.add(path, method, location, "parameter_became_required", "parameter is now required")
            elif old_required and not new_required:
                self.add(path, method, location, "parameter_became_optional", "parameter is no longer required")
            self.compare_schema(
                path, method, location, "request", old_param.get("schema"), new_param.get("schema")
            )

    def compare_request_body(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        if new.get("required") and not old.get("required"):
            self.add(path, method, "requestBody", "request_body_became_required", "request body is now required")
        self.compare_content(path, method, "requestBody", "request", old.get("content") or {}, new.get("content") or {})

    def compare_responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        for status in sorted(set(map(str, old)) | set(map(str, new))):
            location = _join("responses", status)
            old_response = _resolve(self.base, old.get(status, old.get(_as_int(status))))
            new_response = _resolve(self.candidate, new.get(status, new.get(_as_int(status))))
            if new_response is None:
                self.add(path, method, location, "response_removed", "response status was removed")
            elif old_response is None:
                self.add(path, method, location, "response_added", "response status was added")
            else:
                self.compare_content(
                    path, method, location, "response",
                    old_response.get("content") or {}, new_response.get("content") or {},
                )

    def compare_content(
        self, path: str, method: str, location: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        for media_type in sorted(set(old) | set(new)):
            media_location = _join(location, media_type)
            if media_type not in new:
                self.add(path, method, media_location, f"{direction}_media_type_removed", "media type was removed")
            elif media_type not in old:
                self.add(path, method, media_location, f"{direction}_media_type_added", "media type was added")
            else:
                self.compare_schema(
                    path, method, media_location, direction,
                    (old[media_type] or {}).get("schema"), (new[media_type] or {}).get("schema"),
                )

    def compare_schema(
        self, path: str, method: str, location: str, direction: str, old: object, new: object
    ) -> None:
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        key = (id(old), id(new))
        if key in self._active:
            return  # recursive schema already being compared further up
        self._active.add(key)
        try:
            self.compare_type(path, method, location, old, new)
            self.compare_enum(path, method, location, old, new)
            self.compare_properties(path, method, location, direction, old, new)
            self.compare_schema(path, method, _join(location, "items"), direction, old.get("items"), new.get("items"))
        finally:
            self._active.discard(key)

    def compare_type(self, path: str, method: str, location: str, old: Mapping, new: Mapping) -> None:
        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, location, "type_changed", f"type changed from {old_type!r} to {new_type!r}")

    def compare_enum(self, path: str, method: str, location: str, old: Mapping, new: Mapping) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add(path, method, location, "enum_widened", "enum restriction was removed")
            return
        if old_enum is None:
            self.add(path, method, location, "enum_narrowed", "values are now restricted to an enum")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.add(path, method, location, "enum_narrowed", f"enum dropped {sorted(map(repr, removed))}")
        if added:
            self.add(path, method, location, "enum_widened", f"enum added {sorted(map(repr, added))}")

    def compare_properties(
        self, path: str, method: str, location: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _join(location, "properties", name)
            if name not in new_properties:
                self.add(path, method, property_location, f"{direction}_property_removed", "property was removed")
                continue
            if name not in old_properties:
                if direction == "request" and name in new_required:
                    self.add(path, method, property_location, "request_property_added_required", "required property was added")
                elif direction == "request":
                    self.add(path, method, property_location, "request_property_added_optional", "optional property was added")
                else:
                    self.add(path, method, property_location, "response_property_added", "property was added")
                continue
            if name in new_required and name not in old_required:
                self.add(path, method, property_location, f"{direction}_property_became_required", "property is now required")
            elif name in old_required and name not in new_required:
                self.add(path, method, property_location, f"{direction}_property_became_optional", "property is no longer required")
            self.compare_schema(path, method, property_location, direction, old_properties[name], new_properties[name])


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the API changes from ``base`` to ``candidate``.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is non-local, circular or unresolvable.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes)))
