"""Describe invalid calls using only the trusted schemas advertised on this turn."""

from __future__ import annotations

from .task_constraints import parse_lift_height


DISTINCT_TARGETS = ("Choose distinct source_id and destination_id. The source moves and the destination "
                    "stays in place. Check both against the instruction and current measurements.")


def _normalize(value, field):
    # XML arguments can arrive as strings. Follow ObjectTools._validate without
    # editing the model's arguments or returning a repaired call to the executor.
    if field.get("type") == "integer" and isinstance(value, str):
        if len(value) <= 12 and value.isascii() and value.isdecimal():
            return int(value)
    if field.get("type") == "boolean" and isinstance(value, str):
        if value.lower() in ("true", "false"):
            return value.lower() == "true"
    return value


def _valid(value, field):
    if "enum" in field and value not in field["enum"]:
        return False
    kind = field.get("type")
    if kind == "integer":
        return (type(value) is int and ("minimum" not in field or value >= field["minimum"])
                and ("maximum" not in field or value <= field["maximum"]))
    if kind == "number" and field.get("exclusiveMinimum") == 0:
        try:
            distance = parse_lift_height(value)
        except ValueError:
            return False
        return "maximum" not in field or distance <= field["maximum"]
    if kind == "boolean":
        return type(value) is bool
    if kind == "string":
        return isinstance(value, str) and bool(value.strip())
    return True


def _expected(field):
    if field.get("enum"):
        return " or ".join(map(str, field["enum"]))
    kind = field.get("type", "value")
    if kind == "integer" and "maximum" in field:
        return f"integer from {field['minimum']} to {field['maximum']}"
    if kind == "integer" and field.get("minimum") == 1:
        return "positive integer"
    if kind == "number" and field.get("exclusiveMinimum") == 0:
        return "positive finite number in metres"
    return {"string": "non-empty text", "boolean": "true or false"}.get(kind, kind)


def _problems(spec, args):
    fields = spec.get("properties", {})
    issues = []
    values = {}
    for key, field in fields.items():
        if key not in args:
            if key in spec.get("required", ()):
                issues.append(f"Missing {key} ({_expected(field)}).")
            continue
        value = _normalize(args[key], field)
        if _valid(value, field):
            values[key] = value
        else:
            issues.append(f"Invalid {key} ({_expected(field)}).")
            if key == "destination_id" and field.get("type") == "integer":
                issues.append("Use the current numeric object ID of the stationary support.")
    if args.keys() - fields.keys():
        allowed = ", ".join(fields) or "none"
        issues.append(f"Remove extra fields. Allowed fields are {allowed}.")
    if "source_id" in values and values["source_id"] == values.get("destination_id"):
        issues.append(DISTINCT_TARGETS)
    return issues


def correction(name: str, args: dict, tools: list[dict]) -> str:
    """Return an advisory prompt, or '' for a well-formed call.

    This function neither authorizes nor executes an action. No raw function
    name, argument key, value, or exception from the model enters the prompt.
    """
    specs = {f["name"]: f.get("parameters", {}) for item in tools if (f := item.get("function"))}
    if not specs:
        return "No tools are currently available."
    if not isinstance(args, dict):
        return "Supply the parameters as a JSON object for one listed tool."
    if isinstance(name, str) and name in specs:
        chosen = name
        issues = _problems(specs[chosen], args)
        if not issues:
            return ""
    else:
        # Only named fields can identify a tool. An empty request must never
        # become a suggestion to execute a zero-argument motion.
        candidates = {key: _problems(spec, args) for key, spec in specs.items()
                      if args and args.keys() <= spec.get("properties", {}).keys()}
        matches = [key for key, problems in candidates.items() if not problems] or list(candidates)
        if len(matches) != 1:
            names = ", ".join(matches or specs)
            return f"Choose one exact tool name from {names}. Check its required parameters."
        chosen = matches[0]
        issues = candidates[chosen]
    required = ", ".join(specs[chosen].get("required", ())) or "none"
    return " ".join([f"If intended, use <function={chosen}>. Required parameters are {required}.", *issues])
