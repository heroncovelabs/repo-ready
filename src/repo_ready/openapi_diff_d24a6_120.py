"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ChangeRecord` per change plus a ``has_breaking_changes``
gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and the HTTP methods under each path;
* operation and path-level ``parameters``, keyed by ``in`` and ``name``;
* ``requestBody`` and ``responses`` content, per media type and status code;
* schemas: ``type``, ``enum``, ``properties``, ``required`` and ``items``,
  recursing into nested objects and arrays.  Local ``$ref`` pointers such as
  ``#/components/schemas/Pet`` are resolved against their own document.

A change is *breaking* when a client written against the base document may
stop working against the candidate.  :data:`BREAKING_KINDS` lists those
kinds: removed paths, operations, status codes, media types and response
properties; newly required parameters, request bodies and request
properties; narrowed enums and changed types.  Every other kind, such as an
added optional parameter or property, is non-breaking.

Records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_became_required",
        "request_media_type_removed",
        "required_request_property_added",
        "request_property_became_required",
        "response_removed",
        "response_media_type_removed",
        "response_property_removed",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``method`` is the upper-case HTTP method, empty for path-level changes.
    ``location`` points inside the operation, for example
    ``request[application/json].owner.name``, ``response[200]`` or
    ``parameter[query:limit]``; it is empty for path and operation changes.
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
    """The sorted change records of :func:`diff_openapi`."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node``; return ``{}`` for non-mappings."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            raise ValueError(f"cannot resolve $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"cannot resolve $ref {ref!r}")
            node = node[token]
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(path, method.upper(), location, kind, kind in BREAKING_KINDS, message)
        )

    def compare_paths(self) -> None:
        old_paths = self.base.get("paths") or {}
        new_paths = self.candidate.get("paths") or {}
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add("path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add("path_added", path, "", "", f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.compare_path_item(path, _resolve(self.base, old_paths[path]), _resolve(self.candidate, new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_old, in_new = method in old_item, method in new_item
            operation = f"{method.upper()} {path}"
            if in_old and not in_new:
                self.add("operation_removed", path, method, "", f"operation {operation} was removed")
            elif in_new and not in_old:
                self.add("operation_added", path, method, "", f"operation {operation} was added")
            elif in_old and in_new:
                old_op, new_op = _resolve(self.base, old_item[method]), _resolve(self.candidate, new_item[method])
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(
                    path, method,
                    _resolve(self.base, old_op.get("requestBody")),
                    _resolve(self.candidate, new_op.get("requestBody")),
                )
                self.compare_responses(path, method, old_op.get("responses") or {}, new_op.get("responses") or {})

    @staticmethod
    def parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation parameters; the operation wins on clashes."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = _resolve(document, raw)
            merged[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return merged

    def compare_parameters(
        self, path: str, method: str, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        def required(parameter: Mapping) -> bool:
            return parameter.get("in") == "path" or parameter.get("required") is True

        for key in sorted(old.keys() - new.keys()):
            location = f"parameter[{key[0]}:{key[1]}]"
            self.add("parameter_removed", path, method, location, f"{location} was removed")
        for key in sorted(new.keys() - old.keys()):
            location = f"parameter[{key[0]}:{key[1]}]"
            if required(new[key]):
                self.add("required_parameter_added", path, method, location, f"required {location} was added")
            else:
                self.add("parameter_added", path, method, location, f"optional {location} was added")
        for key in sorted(old.keys() & new.keys()):
            location = f"parameter[{key[0]}:{key[1]}]"
            if required(new[key]) and not required(old[key]):
                self.add("parameter_became_required", path, method, location, f"{location} is now required")
            self.compare_schema(
                path, method, location, "request", old[key].get("schema"), new[key].get("schema"), frozenset()
            )

    def compare_request_body(self, path: str, method: str, old_body: Mapping, new_body: Mapping) -> None:
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add("request_body_became_required", path, method, "request", "request body is now required")
        self.compare_content(path, method, "request", "request", old_body.get("content") or {}, new_body.get("content") or {})

    def compare_responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        old_codes = {str(code): response for code, response in old.items()}
        new_codes = {str(code): response for code, response in new.items()}
        for code in sorted(old_codes.keys() - new_codes.keys()):
            self.add("response_removed", path, method, f"response[{code}]", f"response {code} was removed")
        for code in sorted(new_codes.keys() - old_codes.keys()):
            self.add("response_added", path, method, f"response[{code}]", f"response {code} was added")
        for code in sorted(old_codes.keys() & new_codes.keys()):
            old_response = _resolve(self.base, old_codes[code])
            new_response = _resolve(self.candidate, new_codes[code])
            self.compare_content(
                path, method, f"response[{code}]", "response",
                old_response.get("content") or {}, new_response.get("content") or {},
            )

    def compare_content(
        self, path: str, method: str, location: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        for media in sorted(old.keys() - new.keys()):
            self.add(f"{direction}_media_type_removed", path, method, f"{location}[{media}]", f"{location} no longer accepts {media}")
        for media in sorted(new.keys() - old.keys()):
            self.add(f"{direction}_media_type_added", path, method, f"{location}[{media}]", f"{location} now accepts {media}")
        for media in sorted(old.keys() & new.keys()):
            self.compare_schema(
                path, method, f"{location}[{media}]", direction,
                (old[media] or {}).get("schema"), (new[media] or {}).get("schema"), frozenset(),
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old_schema: object,
        new_schema: object,
        active: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_schema)
        new = _resolve(self.candidate, new_schema)
        # Recursive $ref schemas would otherwise be walked forever.
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add("type_changed", path, method, location, f"{location} type changed from {old_type} to {new_type}")

        self.compare_enum(path, method, location, old.get("enum"), new.get("enum"))
        self.compare_properties(path, method, location, direction, old, new, active)

        if "items" in old and "items" in new:
            self.compare_schema(path, method, f"{location}[]", direction, old["items"], new["items"], active)

    def compare_enum(self, path: str, method: str, location: str, old_enum: object, new_enum: object) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add("enum_widened", path, method, location, f"{location} is no longer restricted to an enum")
            return
        if old_enum is None:
            self.add("enum_narrowed", path, method, location, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add("enum_narrowed", path, method, location, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add("enum_widened", path, method, location, f"{location} enum added {added}")

    def compare_properties(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old: Mapping,
        new: Mapping,
        active: frozenset[tuple[int, int]],
    ) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())

        for name in sorted(old_properties.keys() - new_properties.keys()):
            child = f"{location}.{name}"
            self.add(f"{direction}_property_removed", path, method, child, f"{child} was removed")
        for name in sorted(new_properties.keys() - old_properties.keys()):
            child = f"{location}.{name}"
            if direction == "request" and name in new_required:
                self.add("required_request_property_added", path, method, child, f"required {child} was added")
            else:
                self.add(f"{direction}_property_added", path, method, child, f"{child} was added")
        for name in sorted(old_properties.keys() & new_properties.keys()):
            child = f"{location}.{name}"
            if direction == "request" and name in new_required and name not in old_required:
                self.add("request_property_became_required", path, method, child, f"{child} is now required")
            self.compare_schema(path, method, child, direction, old_properties[name], new_properties[name], active)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The current OpenAPI 3.x document as a parsed mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not a resolvable local pointer.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes)))
