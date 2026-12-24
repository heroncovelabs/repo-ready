"""Compare two OpenAPI 3.x documents and classify breaking vs non-breaking changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (as dicts) and returns an :class:`OpenApiDiffReport` holding
sorted :class:`ChangeRecord` entries and a ``has_breaking_changes`` verdict.

The supported subset covers:

* ``paths`` and their HTTP methods (``get``, ``post``, ...);
* operation parameters, merged with path-level parameters and keyed by
  ``(in, name)``;
* ``requestBody`` JSON schemas per media type;
* ``responses`` status codes and their JSON schemas per media type.

Schemas are compared recursively through ``properties`` and ``items``.
Local ``$ref`` pointers (``#/...``) are resolved against each document;
recursive references are followed only once per walk.

A change is *breaking* when an existing client may stop working:

* removed paths, operations, parameters, response status codes, request or
  response media types;
* new required parameters, parameters that became required, new required
  request properties, request properties that became required;
* removed request or response properties, changed ``type``, narrowed
  ``enum`` values.

Additive optional parameters and properties, new paths, operations,
response codes, widened enums and relaxed requirements are non-breaking.

Records are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "ChangeRecord",
    "HTTP_METHODS",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys recognised inside a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_media_type_removed",
        "required_request_property_added",
        "request_property_became_required",
        "request_property_removed",
        "response_status_removed",
        "response_media_type_removed",
        "response_property_removed",
        "type_changed",
        "enum_narrowed",
    }
)


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``path`` is the OpenAPI path template and ``method`` the lower-case HTTP
    method (empty for path-level changes).  ``location`` pinpoints the change
    inside the operation, such as ``request.application/json.user.name``.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records and the gate verdict."""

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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _resolve(document: Mapping, node: object, seen: frozenset[str]) -> tuple[Mapping, frozenset[str]]:
    """Follow local ``$ref`` pointers; return ``{}`` for unresolvable or cyclic refs."""
    node = _mapping(node)
    while isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}, seen
        seen = seen | {ref}
        target: object = document
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        node = _mapping(target)
    return node, seen


def _parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for raw in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
        parameter, _ = _resolve(document, raw, frozenset())
        if "name" in parameter:
            merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return merged


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("required") is True or parameter.get("in") == "path"


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(ChangeRecord(kind, path, method, location, kind in BREAKING_KINDS, message))

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) - set(candidate_paths)):
            self.add("path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(set(candidate_paths) - set(base_paths)):
            self.add("path_added", path, "", "", f"path {path} was added")
        for path in sorted(set(base_paths) & set(candidate_paths)):
            self.compare_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            label = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self.add("operation_removed", path, method, "", f"{label} was removed")
            elif in_candidate and not in_base:
                self.add("operation_added", path, method, "", f"{label} was added")
            elif in_base:
                base_op, candidate_op = _mapping(base_item[method]), _mapping(candidate_item[method])
                self.compare_parameters(
                    path, method,
                    _parameters(self.base, base_item, base_op),
                    _parameters(self.candidate, candidate_item, candidate_op),
                )
                self.compare_request(path, method, base_op, candidate_op)
                self.compare_responses(path, method, base_op, candidate_op)

    def compare_parameters(
        self, path: str, method: str, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = f"parameters.{key[0]}.{key[1]}"
            if key not in candidate:
                self.add("parameter_removed", path, method, location, f"parameter {key[1]!r} ({key[0]}) was removed")
            elif key not in base:
                required = _is_required(candidate[key])
                kind = "required_parameter_added" if required else "optional_parameter_added"
                state = "required" if required else "optional"
                self.add(kind, path, method, location, f"{state} parameter {key[1]!r} ({key[0]}) was added")
            else:
                was_required, now_required = _is_required(base[key]), _is_required(candidate[key])
                if now_required and not was_required:
                    self.add("parameter_became_required", path, method, location, f"parameter {key[1]!r} is now required")
                elif was_required and not now_required:
                    self.add("parameter_became_optional", path, method, location, f"parameter {key[1]!r} is now optional")
                self.compare_schema(
                    path, method, location, "parameter",
                    (base[key].get("schema"), frozenset()), (candidate[key].get("schema"), frozenset()),
                )

    def compare_request(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_body, _ = _resolve(self.base, base_op.get("requestBody"), frozenset())
        candidate_body, _ = _resolve(self.candidate, candidate_op.get("requestBody"), frozenset())
        self.compare_content(path, method, "request", _mapping(base_body.get("content")), _mapping(candidate_body.get("content")))

    def compare_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        base_codes = {str(code): code for code in base_responses}
        candidate_codes = {str(code): code for code in candidate_responses}
        for code in sorted(set(base_codes) | set(candidate_codes)):
            location = f"responses.{code}"
            if code not in candidate_codes:
                self.add("response_status_removed", path, method, location, f"response {code} was removed")
            elif code not in base_codes:
                self.add("response_status_added", path, method, location, f"response {code} was added")
            else:
                base_response, _ = _resolve(self.base, base_responses[base_codes[code]], frozenset())
                candidate_response, _ = _resolve(self.candidate, candidate_responses[candidate_codes[code]], frozenset())
                self.compare_content(
                    path, method, location,
                    _mapping(base_response.get("content")), _mapping(candidate_response.get("content")),
                )

    def compare_content(self, path: str, method: str, prefix: str, base: Mapping, candidate: Mapping) -> None:
        direction = "request" if prefix == "request" else "response"
        for media_type in sorted(set(base) | set(candidate)):
            location = f"{prefix}.{media_type}"
            if media_type not in candidate:
                self.add(f"{direction}_media_type_removed", path, method, location, f"{location} was removed")
            elif media_type not in base:
                self.add(f"{direction}_media_type_added", path, method, location, f"{location} was added")
            else:
                self.compare_schema(
                    path, method, location, direction,
                    (_mapping(base[media_type]).get("schema"), frozenset()),
                    (_mapping(candidate[media_type]).get("schema"), frozenset()),
                )

    def compare_schema(
        self, path: str, method: str, location: str, direction: str,
        base_entry: tuple[object, frozenset[str]], candidate_entry: tuple[object, frozenset[str]],
    ) -> None:
        base, base_seen = _resolve(self.base, *base_entry)
        candidate, candidate_seen = _resolve(self.candidate, *candidate_entry)

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.add(
                "type_changed", path, method, location,
                f"{location} type changed from {base['type']!r} to {candidate['type']!r}",
            )

        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is not None or candidate_enum is not None:
            old = {_canonical(value) for value in base_enum} if base_enum is not None else None
            new = {_canonical(value) for value in candidate_enum} if candidate_enum is not None else None
            if new is not None and (old is None or old - new):
                dropped = ", ".join(sorted(old - new)) if old is not None else "unrestricted values"
                self.add("enum_narrowed", path, method, location, f"{location} enum no longer allows {dropped}")
            if old is not None and (new is None or new - old):
                gained = ", ".join(sorted(new - old)) if new is not None else "any value"
                self.add("enum_widened", path, method, location, f"{location} enum now allows {gained}")

        if direction != "parameter":
            self.compare_properties(path, method, location, direction, base, candidate, base_seen, candidate_seen)

        if "items" in base and "items" in candidate:
            self.compare_schema(
                path, method, f"{location}[]", direction,
                (base["items"], base_seen), (candidate["items"], candidate_seen),
            )

    def compare_properties(
        self, path: str, method: str, location: str, direction: str,
        base: Mapping, candidate: Mapping, base_seen: frozenset[str], candidate_seen: frozenset[str],
    ) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())

        for name in sorted(set(base_properties) | set(candidate_properties)):
            child = f"{location}.{name}"
            if name not in candidate_properties:
                self.add(f"{direction}_property_removed", path, method, child, f"{child} was removed")
            elif name not in base_properties:
                if direction == "request" and name in candidate_required:
                    self.add("required_request_property_added", path, method, child, f"required {child} was added")
                else:
                    self.add(f"{direction}_property_added", path, method, child, f"optional {child} was added")
            else:
                if direction == "request" and name in candidate_required and name not in base_required:
                    self.add("request_property_became_required", path, method, child, f"{child} is now required")
                self.compare_schema(
                    path, method, child, direction,
                    (base_properties[name], base_seen), (candidate_properties[name], candidate_seen),
                )


def _sort_key(change: ChangeRecord) -> tuple[str, int, str, str]:
    method_order = HTTP_METHODS.index(change.method) if change.method else -1
    return (change.path, method_order, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from ``base`` to ``candidate``.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        breaks existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
