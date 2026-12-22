"""Conservative action constraints from the public English description only."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
import re

from .finish_requirements import _SCORING, finish_requirements


def parse_lift_height(value) -> float:
    """Validate metres from Python, JSON or decimal text from a chat template."""
    if isinstance(value, str) and len(value) <= 64 and re.fullmatch(
            r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        value = float(value)
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            metres = float(value)
        except OverflowError:
            pass
        else:
            if isfinite(metres) and metres > 0:
                return metres
    raise ValueError("lift_height_m must be a positive finite distance in metres.")


@dataclass(frozen=True)
class TaskConstraints:
    """Minimum displacement in metres and colors in the direction *as written*."""

    min_lift_m: float = 0.0
    keep_holding: bool = False
    color_order: tuple[str, ...] = ()
    order_requested: bool = False
    group_size: int = 0
    top_first: bool | None = None

    def lift_m(self, requested=None) -> float:
        """Use the same effective displacement for planning and retry grouping."""
        return self.min_lift_m if requested is None else max(self.min_lift_m, parse_lift_height(requested))

    def render(self) -> str:
        """Display only parsed quantities, known color words and fixed guidance."""
        lines = []
        if self.min_lift_m:
            lines.append(f"Raise the object at least {self.min_lift_m:g} m relative to its starting height. "
                         "Allow clearance for strict thresholds.")
        if self.keep_holding:
            lines.append("Finish with the requested object still held. Verify the grasp and preserve it.")
        if self.order_requested:
            if self.color_order and all(c in _COLORS for c in self.color_order):
                lines.append("The specified sequence is " + ", ".join(self.color_order)
                             + ". Follow the direction given in the task.")
            else:
                lines.append("Required color order is unknown. Do not guess a sequence or claim it was verified.")
        return "\n".join(lines)


# A vertical displacement is different from a world height, a ceiling or
# distance to another object. Ignore ranges, multisided comparisons and
# conflicting distances for different parts of a task.
_LIFT = re.compile(
    r"\b(?:raise|lift|elevate|pick up) (?P<object>(?:[a-z]+[ -]){0,12}?)"
    r"(?:by )?(?:at least |more than |greater than |over |>=? ?)?"
    r"(?P<quantity>[0-9]{1,6}(?:\.[0-9]{1,6})?|\.[0-9]{1,6}) *"
    r"(?P<unit>mm|cm|m|(?:milli|centi)?met(?:er|re)s?)\b"
)
_RELATIVE = re.compile(
    r" (?:above|(?:up )?from|relative to) (?:(?:its|their|the) )?"
    r"(?:initial|original|starting|current) (?:placement |supporting )?"
    r"(?:height|position|level|surface)s?\b"
)
_EXCLUDED = re.compile(r"\b(?:no|not|never|neither|without|don['’]t|avoid|optional|opponent|demonstrator|other robot)\b")
_NEXT_OBJECT = re.compile(
    r"\b(?:then|next|afterwards?|finally)\b[, ]+(?:pick up|lift|raise|grab|grasp|stack|transfer|move) "
    r"(?!it\b|them\b|the same\b)"
)
_AMBIGUOUS = re.compile(
    r"\b(?:at most|less than|below|under|maximum|to|from|between|height|exactly|approximately|about|"
    r"around|upwards of|arm|wrist|gripper|camera|hand|tool|end effector)\b"
)
_OPTIONAL = re.compile(r" (?:is )?(?:optional|unnecessary|not (?:required|needed|necessary))\b")
_HOLD = re.compile(
    r"\b(?:finish|end|complete)(?: the (?:task|episode))? (?:while )?(?:still )?holding\b"
    r"|\b(?:finish|end|complete)(?: the (?:task|episode))? with (?:[a-z-]+ ){0,12}?"
    r"(?:held|gripped|grasped|in (?:the |its |your )?(?:left |right )?gripper)\b"
    r"|\bkeep (?:holding|(?:[a-z-]+ ){1,8}?(?:held|grasped|gripped))\b"
    r"(?:.{0,80}\b(?:at|through|until) (?:the )?(?:end|completion|finish)\b|(?: [a-z-]+){0,6}$)"
)
_TEMPORARY = re.compile(r"\b(?:during|until (?!the end|completion)|while moving|before|temporarily|briefly)\b")
_NO_LOAD = re.compile(r"\b(?:no|not|nothing|neither|empty|released|unheld)\b")
_ORDER = re.compile(
    r"\b(?:colou?r (?:order|sequence)|(?:order|sequence) of (?:the )?colou?rs|"
    r"(?:bottom[- ]to[- ]top|top[- ]to[- ]bottom)(?: colou?r)?(?: order| sequence)?|"
    r"in (?:the )?(?:following |this )?(?:order|sequence))\b"
)
_COLORS = frozenset("red blue green yellow orange purple violet black white gray grey brown pink "
                    "cyan magenta teal turquoise beige gold silver lime navy maroon".split())
_COLOR = re.compile(r"\b(?:colou?r(?:s|ed)?|" + "|".join(sorted(_COLORS)) + r")\b")
_SEPARATOR = re.compile(r"\s*(?:,|→|->|then|and|followed by)\s*(?:(?:and |then )?finally |and |then )?")
_COUNTS = {word: i for i, word in enumerate(
    "two three four five six seven eight nine ten eleven twelve".split(), start=2)}
_GROUP_COUNT = re.compile(
    r"\b(?:stack|nest|pile|group|combine|gather|assemble|place|put) (?:all )?(?:the )?"
    r"(?P<count>" + "|".join(_COUNTS) + r"|[2-9]|[1-9][0-9]) (?!mm\b|cm\b|m\b|or\b|to\b)"
    r"(?:[a-z-]+ ){0,3}[a-z-]+s\b")


def _displacement(sentence: str) -> float:
    match = _LIFT.search(sentence)
    if (not match or _EXCLUDED.search(sentence[:match.start("quantity")])
            or _AMBIGUOUS.search(match["object"]) or _LIFT.search(sentence, match.end())):
        return 0.0
    suffix = sentence[match.end():]
    if _OPTIONAL.search(suffix) or re.search(r"\b(?:or|by) [0-9.]", suffix):
        return 0.0
    if not (_RELATIVE.match(suffix) or re.match(r"(?: upwards?)?(?:$|,| and | then | without | before )", suffix)):
        return 0.0
    unit = match["unit"]
    divisor = 1000 if unit == "mm" or unit.startswith("milli") else 100 if unit.startswith("c") else 1
    return float(match["quantity"]) / divisor


def _sequence(sentence: str) -> tuple[str, ...] | None:
    match = _ORDER.search(sentence)
    if not match or re.search(r"\b(?:no|not|never|any|optional|ignore|without)\b", sentence[:match.end()]):
        return None
    suffix = sentence[match.end():].strip(" :,=-")
    if not _COLOR.search(sentence):
        return None  # an order of operations without a color constraint
    if _OPTIONAL.match(sentence[match.end():]):
        return None
    # A direction can precede the list marker in the same sentence. Only
    # trim an explicit closing action, never arbitrary unknown list items.
    suffix = re.sub(r"^in (?:the )?(?:following |this )?(?:order|sequence)\b\s*:?\s*", "", suffix)
    suffix = re.sub(r"^from (?:bottom[- ]to[- ]top|top[- ]to[- ]bottom)\b\s*[:,]?\s*", "", suffix)
    suffix = re.sub(r"^(?:use|must be|is|of|should be|as follows)\b\s*:?\s*", "", suffix)
    suffix = re.sub(r",?\s+then (?:reset|return|open) (?:the |both )?(?:robot )?"
                    r"(?:arms?|grippers?)(?: (?:home|to (?:the )?origin))?$", "", suffix)
    suffix = re.sub(r" from (?:bottom[- ]to[- ]top|top[- ]to[- ]bottom)$", "", suffix)
    parts = _SEPARATOR.split(suffix)
    if 2 <= len(parts) <= 12 and all(c in _COLORS for c in parts):
        return tuple(parts)
    return ()  # An incomplete or ambiguous list cannot determine an order.


def task_constraints(instruction: str | None) -> TaskConstraints:
    """Ignore scores, private state and ambiguous alternatives."""
    if not isinstance(instruction, str):
        return TaskConstraints()
    text = _SCORING.split(instruction.casefold(), maxsplit=1)[0]
    sentences = re.split(r"[!?;]|\.(?![0-9])", " ".join(text.split()))
    lifts = set()
    orders = set()
    directions = set()
    counts = set()
    requested = False
    keep = False
    for sentence in sentences:
        sentence = sentence.strip()
        if not _EXCLUDED.search(sentence):
            for number in _GROUP_COUNT.findall(sentence):
                counts.add(int(number) if number.isdecimal() else _COUNTS[number])
        if lift := _displacement(sentence):
            lifts.add(lift)
        if (order := _sequence(sentence)) is not None:
            requested = True
            if order:
                orders.add(order)
                directions.update(re.findall(r"\b(?:top[- ]to[- ]bottom|bottom[- ]to[- ]top)\b", sentence))
        held = _HOLD.search(sentence)
        if (held and not _EXCLUDED.search(sentence[:held.start()]) and not _OPTIONAL.search(sentence)
                and not _NO_LOAD.search(sentence[held.start():]) and not _TEMPORARY.search(sentence[held.start():])):
            keep = True
        if re.search(r"\b(?:release|drop|put down|let go of)\b", sentence) and not _EXCLUDED.search(sentence):
            keep = False
    return TaskConstraints(
        min_lift_m=lifts.pop() if len(lifts) == 1 and not _NEXT_OBJECT.search(text) else 0.0,
        keep_holding=keep and not finish_requirements(text).open_grippers,
        color_order=next(iter(orders)) if len(orders) == 1 else (),
        order_requested=requested,
        group_size=next(iter(counts)) if len(counts) == 1 else 0,
        top_first=next(iter(directions)).startswith("top") if len(directions) == 1 else None,
    )
