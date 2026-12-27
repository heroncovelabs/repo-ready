"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a
*candidate* document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and
a ``has_breaking_changes`` gate verdict.

The comparison covers this subset of the spec:

* ``paths`` and their HTTP methods: a removed operation is breaking, an
  added one is not.
* ``parameters`` (path-level merged with operation-level, keyed by ``in``
  and ``name``): a new required parameter, or one that became required, is
  breaking; a new optional parameter, a removed parameter and a parameter
  that became optional are not.
* ``requestBody``: the body becoming required and a removed media type are
  breaking; the schema of each kept media type is compared in the request
  direction.
* ``responses``: a removed status code or media type is breaking, an added
  one is not; the schema of each kept media type is compared in the
  response direction.

Schemas are compared recursively through ``properties`` and ``items``:

* a changed ``type`` and a narrowed ``enum`` are always breaking, a
  widened ``enum`` never is;
* in requests, a newly required field is breaking, while added optional
  fields and removed fields are not;
* in responses, a removed property and a property that is no longer
  required are breaking, while added properties are not.

``$ref`` is not resolved; referenced schemas are compared as written.

Changes are sorted by path, method, location, kind and message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation (``method`` is upper
    case).  ``location`` points inside the operation, for example
    ``parameters/query/limit`` or
    ``responses/200/application/json/properties/id``; it is empty for
    changes to the operation itself.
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
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(location: str, *parts: str) -> str:
    return "/".join(part for part in (location, *parts) if part)


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item, operation):
        for parameter in source.get("parameters") or ():
            if isinstance(parameter, Mapping) and "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return merged


class _Differ:
    def __init__(self) -> None:
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(self.path, self.method, location, kind, breaking, message))

    def compare_paths(self, base: Mapping, candidate: Mapping) -> None:
        base_paths = _mapping(base.get("paths"))
        candidate_paths = _mapping(candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            base_item = _mapping(base_paths.get(path))
            candidate_item = _mapping(candidate_paths.get(path))
            for method in HTTP_METHODS:
                self.path, self.method = path, method.upper()
                endpoint = f"{self.method} {path}"
                if method in base_item and method not in candidate_item:
                    self.add("", "endpoint_removed", True, f"{endpoint} was removed")
                elif method not in base_item and method in candidate_item:
                    self.add("", "endpoint_added", False, f"{endpoint} was added")
                elif method in base_item:
                    self.compare_operation(base_item, candidate_item, method)

    def compare_operation(self, base_item: Mapping, candidate_item: Mapping, method: str) -> None:
        base_operation = _mapping(base_item[method])
        candidate_operation = _mapping(candidate_item[method])
        self.compare_parameters(
            _parameters(base_item, base_operation), _parameters(candidate_item, candidate_operation)
        )
        self.compare_request_body(
            _mapping(base_operation.get("requestBody")), _mapping(candidate_operation.get("requestBody"))
        )
        self.compare_responses(
            _mapping(base_operation.get("responses")), _mapping(candidate_operation.get("responses"))
        )

    def compare_parameters(
        self, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate:
                self.add(location, "parameter_removed", False, f"{label} was removed")
                continue
            now_required = candidate[key].get("required") is True
            if key not in base:
                if now_required:
                    self.add(location, "required_parameter_added", True, f"required {label} was added")
                else:
                    self.add(location, "optional_parameter_added", False, f"optional {label} was added")
                continue
            was_required = base[key].get("required") is True
            if now_required and not was_required:
                self.add(location, "parameter_became_required", True, f"{label} is now required")
            elif was_required and not now_required:
                self.add(location, "parameter_became_optional", False, f"{label} is no longer required")
            self.compare_schema(
                _mapping(base[key].get("schema")), _mapping(candidate[key].get("schema")), location, "request"
            )

    def compare_request_body(self, base: Mapping, candidate: Mapping) -> None:
        if base.get("required") is not True and candidate.get("required") is True:
            self.add("requestBody", "request_body_became_required", True, "request body is now required")
        self.compare_content(
            _mapping(base.get("content")), _mapping(candidate.get("content")), "requestBody", "request"
        )

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        # YAML loaders often parse status codes as ints; compare them as strings.
        base = {str(status): response for status, response in base.items()}
        candidate = {str(status): response for status, response in candidate.items()}
        for status in sorted(set(base) | set(candidate)):
            location = _join("responses", status)
            if status not in candidate:
                self.add(location, "response_status_removed", True, f"response {status} was removed")
            elif status not in base:
                self.add(location, "response_status_added", False, f"response {status} was added")
            else:
                self.compare_content(
                    _mapping(_mapping(base[status]).get("content")),
                    _mapping(_mapping(candidate[status]).get("content")),
                    location,
                    "response",
                )

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        for media_type in sorted(set(base) | set(candidate)):
            media_location = _join(location, media_type)
            if media_type not in candidate:
                self.add(media_location, "media_type_removed", True, f"{direction} media type {media_type} was removed")
            elif media_type not in base:
                self.add(media_location, "media_type_added", False, f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    _mapping(_mapping(base[media_type]).get("schema")),
                    _mapping(_mapping(candidate[media_type]).get("schema")),
                    media_location,
                    direction,
                )

    def compare_schema(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        if base == candidate:
            return
        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.add(
                location, "type_changed", True,
                f"{location} type changed from {base['type']!r} to {candidate['type']!r}",
            )
        self.compare_enum(base, candidate, location)
        self.compare_properties(base, candidate, location, direction)
        base_items, candidate_items = base.get("items"), candidate.get("items")
        if isinstance(base_items, Mapping) and isinstance(candidate_items, Mapping):
            self.compare_schema(base_items, candidate_items, _join(location, "items"), direction)

    def compare_enum(self, base: Mapping, candidate: Mapping, location: str) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            self.add(location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if base_enum is None:
            self.add(location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        removed = sorted(map(repr, (value for value in base_enum if value not in candidate_enum)))
        added = sorted(map(repr, (value for value in candidate_enum if value not in base_enum)))
        if removed:
            self.add(location, "enum_narrowed", True, f"{location} enum dropped {', '.join(removed)}")
        if added:
            self.add(location, "enum_widened", False, f"{location} enum added {', '.join(added)}")

    def compare_properties(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        request = direction == "request"

        for name in sorted(set(base_properties) | set(candidate_properties)):
            field = _join(location, "properties", name)
            if name not in candidate_properties:
                self.add(field, "property_removed", not request, f"{direction} property {field} was removed")
                continue
            now_required = name in candidate_required
            if name not in base_properties:
                if request and now_required:
                    self.add(field, "required_property_added", True, f"required request property {field} was added")
                else:
                    self.add(field, "property_added", False, f"{direction} property {field} was added")
            else:
                was_required = name in base_required
                if now_required and not was_required:
                    self.add(field, "property_became_required", request, f"{direction} property {field} is now required")
                elif was_required and not now_required:
                    self.add(
                        field, "property_became_optional", not request,
                        f"{direction} property {field} is no longer required",
                    )
                self.compare_schema(
                    _mapping(base_properties[name]), _mapping(candidate_properties[name]), field, direction
                )


def _sort_key(change: ApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI document, as a dict.
        candidate: The proposed OpenAPI document, as a dict.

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
    differ = _Differ()
    differ.compare_paths(base, candidate)
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
